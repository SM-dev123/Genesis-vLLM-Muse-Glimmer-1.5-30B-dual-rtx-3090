# SPDX-License-Identifier: Apache-2.0
"""Genesis Glimmer: the Muse Glimmer 1.5 30B text decoder in the Genesis served form.

Checkpoint: rotated GPTQ W4 (group 128) built by the port's convert.py and package_weights.py.
The residual stream lives in the basis r = h R, R = diag(signs) H512 (13 blocks over 6656). The
pre-norm gains are folded into the consuming weights. The post-norm gains stay in the native basis
and are applied before the rotation, inside the fused post kernel.

Output head ("cabeza": "nativa"): lm_head is Glimmer's native W and model.norm.weight its real final
gain g. The rows that need logits are un-rotated and scaled by g before the head (N(h) g = N(r) R^T g).
Folding g into a rotated head, as Genesis does for Qwen, is exact for the target but forces the DFlash2
draft (which shares the head) to divide by g: Glimmer's g has entries down to 1.9e-5, so PN149's
h / g overflowed fp16 and no draft token was ever accepted. With the native head the draft uses it
as stock DFlash2 does, and the gain removes the massive-activation channels before A8.

Per layer, one step is:

  qkvg Marlin W4A8 (4352 columns per rank) -> Glimmer attention backend (K norm, RoPE, H128, INT8 KV,
  SK-30 decode or dequantized FlashInfer prefill) -> SK-25 (sigmoid gate, H128, INT8) -> o_proj
  Marlin -> PN152/PN120 reduce -> post kernel (norm, gain, rotate, residual, next INT8 input) ->
  gate_up Marlin -> Glimmer SK-23 (SiLU, H256, INT8) -> down Marlin -> reduce -> post kernel.

No path falls back silently: a missing Genesis kernel or backend raises at load.
"""
from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models import muse_glimmer as stock
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm._genesis import had_salidas  # noqa: F401  registers genesis::pn154_cabeza_q8
from . import kernels as K
from .attention import GlimmerLayer

ROTATION = "glimmer-h512-v1"
SEED = 20260924
log = init_logger("vllm.genesis_glimmer")


def rotation_signs(n: int) -> torch.Tensor:
    """The conversion's signs (Genesis SEMILLA), recomputed on CPU."""
    g = torch.Generator().manual_seed(SEED)
    return (torch.randint(0, 2, (n,), generator=g, device="cpu") * 2 - 1).to(torch.int8)


def hadamard512() -> torch.Tensor:
    """Normalized Sylvester H512, the block of the conversion's R (Genesis idiotsavant.hadamard)."""
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 512:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / 512 ** 0.5).float()


def gemm(lin, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    from vllm._genesis import rot_down
    k = rot_down._marlin_int8(lin)
    if k is None:
        raise RuntimeError(f"[Glimmer] {getattr(lin, 'prefix', '?')} is not on Marlin W4A8 "
                           "(set VLLM_MARLIN_INPUT_DTYPE=int8)")
    return rot_down._gemm_int8(lin, k, q, s)


def reduce(y: torch.Tensor) -> torch.Tensor:
    from vllm._genesis import ar_int8
    if ar_int8.activo():
        return ar_int8.all_reduce_int8(y)
    return tensor_model_parallel_all_reduce(y)


class GlimmerAttention(nn.Module):
    def __init__(self, config, cache_config, quant_config, prefix: str, freq: torch.Tensor):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.layer_idx = extract_layer_index(prefix)
        self.num_heads = config.num_attention_heads // tp
        self.num_kv_heads = max(1, config.num_key_value_heads // tp)
        if (tp, self.num_heads, self.num_kv_heads, config.head_dim) != (2, 16, 1, 128):
            raise ValueError("Genesis Glimmer kernels are built for TP2: 16 query heads and one KV head "
                             "of 128 dims per rank")
        self.q_size = self.num_heads * 128
        self.kv_size = self.num_kv_heads * 128
        self.use_rope = config.no_rope_layers[self.layer_idx] == 1
        hidden = config.hidden_size
        heads = config.num_attention_heads * 128
        kv = config.num_key_value_heads * 128
        self.qkvg_proj = MergedColumnParallelLinear(hidden, [heads, kv, kv, heads], bias=False,
                                                    quant_config=quant_config, prefix=f"{prefix}.qkvg_proj")
        self.o_proj = RowParallelLinear(heads, hidden, bias=False, quant_config=quant_config,
                                        reduce_results=False, prefix=f"{prefix}.o_proj")
        window = config.sliding_window if self.use_rope else None
        self.attn = Attention(self.num_heads, 128, 128 ** -0.5, num_kv_heads=self.num_kv_heads,
                              cache_config=cache_config, quant_config=quant_config, logits_soft_cap=None,
                              per_layer_sliding_window=window, prefix=f"{prefix}.attn")
        if type(self.attn.impl).__name__ != "ImplGlimmer":
            raise RuntimeError("[Glimmer] the attention backend is not Genesis Glimmer: start vLLM with "
                               "--attention-backend TRITON_ATTN and GENESIS_GLIMMER=1")
        self.attn.impl.glimmer = GlimmerLayer(self.use_rope, window or 0, freq)


class GlimmerMLP(nn.Module):
    def __init__(self, config, quant_config, prefix: str):
        super().__init__()
        if config.hidden_activation != "silu":
            raise ValueError("MuseGlimmer uses SiLU")
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2,
                                                       bias=False, quant_config=quant_config,
                                                       prefix=f"{prefix}.gate_up_proj")
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=False,
                                           quant_config=quant_config, reduce_results=False,
                                           prefix=f"{prefix}.down_proj")


class GlimmerDecoderLayer(nn.Module):
    def __init__(self, config, cache_config, quant_config, prefix: str, freq: torch.Tensor):
        super().__init__()
        self.self_attn = GlimmerAttention(config, cache_config, quant_config, f"{prefix}.self_attn", freq)
        self.mlp = GlimmerMLP(config, quant_config, f"{prefix}.mlp")
        self.post_attention_layernorm = stock.MuseGlimmerRMSNorm(config.hidden_size, eps=config.post_norm_eps,
                                                                 weight_offset=1)
        self.post_feedforward_layernorm = stock.MuseGlimmerRMSNorm(config.hidden_size, eps=config.post_norm_eps,
                                                                   weight_offset=1)
        self.register_buffer("gain_attn", torch.ones(config.hidden_size, dtype=torch.float32), persistent=False)
        self.register_buffer("gain_mlp", torch.ones(config.hidden_size, dtype=torch.float32), persistent=False)

    def forward(self, positions, r, q, s, signs, next_scale):
        a = self.self_attn
        z = gemm(a.qkvg_proj, q, s)
        Q, KV = a.q_size, a.kv_size
        o = a.attn(z[:, :Q], z[:, Q:Q + KV], z[:, Q + KV:Q + 2 * KV])
        gs = a.o_proj.input_global_scale
        q, s = torch.ops.genesis.pn154_cabeza_q8(o, z[:, Q + 2 * KV:], gs, gs, 1, 128, 0.0)
        y = reduce(gemm(a.o_proj, q, s))
        r, q, s = K.post_q8(y, r, self.gain_attn, signs, self.mlp.gate_up_proj.input_global_scale)
        z = gemm(self.mlp.gate_up_proj, q, s)
        q, s = K.silu_q8(z, self.mlp.down_proj.input_global_scale)
        y = reduce(gemm(self.mlp.down_proj, q, s))
        return K.post_q8(y, r, self.gain_mlp, signs, next_scale)


@support_torch_compile
class GenesisGlimmerModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = stock._text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        if vllm_config.model_config.dtype != torch.float16:
            raise ValueError("Genesis Glimmer runs fp16 activations (--dtype float16)")
        if cache_config.cache_dtype != "int8_per_token_head":
            raise ValueError("Genesis Glimmer needs --kv-cache-dtype int8_per_token_head")
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.embed_norm = stock.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
        theta = float(config.rope_parameters["rope_theta"])
        freq = 1.0 / (theta ** (torch.arange(0, 128, 2, dtype=torch.float) / 128))
        self.register_buffer("rope_freq", freq, persistent=False)
        self.register_buffer("signs", rotation_signs(config.hidden_size).to(freq.device, torch.float16),
                             persistent=False)
        # head_input(): R^T = H512 blocks then signs, and the final gain (filled in load_weights).
        self.register_buffer("hadamard", hadamard512().to(freq.device), persistent=False)
        self.register_buffer("signs_gain", rotation_signs(config.hidden_size).to(freq.device, torch.float32),
                             persistent=False)
        self.register_buffer("unit", torch.ones(1, dtype=torch.float32), persistent=False)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: GlimmerDecoderLayer(config, cache_config, quant_config, prefix, self.rope_freq),
            prefix=f"{prefix}.layers",
        )
        self.norm = stock.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # The hidden state handed to vLLM is the weightless norm of the rotated residual. The real
        # gain (self.norm.weight, native basis) is applied with the inverse rotation in head_input().
        self.final_norm = stock.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if not (get_pp_group().is_first_rank and get_pp_group().is_last_rank):
            raise NotImplementedError("Genesis Glimmer runs without pipeline parallelism")
        r = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        r = r.contiguous()
        aux = self._maybe_add_hidden_state([], self.start_layer, r, None)
        layers = self.layers
        n = len(layers)
        q, s = K.norm_q8(r, layers[0].self_attn.qkvg_proj.input_global_scale)
        for i in range(n):
            nxt = layers[i + 1].self_attn.qkvg_proj.input_global_scale if i + 1 < n else self.unit
            r, q, s = layers[i](positions, r, q, s, self.signs, nxt)
            self._maybe_add_hidden_state(aux, i + 1, r, None)
        h = self.final_norm(r)
        if len(aux) > 0:
            return h, aux
        return h

    def head_input(self, h: torch.Tensor) -> torch.Tensor:
        """N(r) -> N(h) * g for the native head: blockwise H512, signs (R^T), then the final gain."""
        x = h.float().view(-1, 13, 512) @ self.hadamard
        return (x.view(-1, 6656) * self.signs_gain).to(h.dtype)


@MULTIMODAL_REGISTRY.register_processor(
    stock.MuseGlimmerMultiModalProcessor,
    info=stock.MuseGlimmerProcessingInfo,
    dummy_inputs=stock.MuseGlimmerDummyInputsBuilder,
)
class GenesisGlimmerForCausalLM(stock.MuseGlimmerForCausalLM):
    packed_modules_mapping = {
        "qkvg_proj": ["q_proj", "k_proj", "v_proj", "gate_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        text_config = stock._text_config(config)
        vision_config = stock._vision_config(config) if stock._muse_glimmer_has_vision(config) else None
        rot = getattr(config, "genesis_rotacion", None)
        if not rot or rot.get("version") != ROTATION:
            raise ValueError(f"[Glimmer] checkpoint is not a {ROTATION} Genesis conversion")
        if rot["signos"] != rotation_signs(text_config.hidden_size).tolist():
            raise ValueError("[Glimmer] rotation signs differ from the conversion seed")
        if rot.get("cabeza") != "nativa":
            raise ValueError("[Glimmer] the checkpoint folds the final gain into a rotated lm_head; this build "
                             "needs the native head (genesis_rotacion.cabeza = nativa, see rehead.py)")
        quant_config = vllm_config.quant_config
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = vision_config is not None
        with self._mark_language_model(vllm_config):
            self.model = GenesisGlimmerModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if self.has_vision:
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.vision_encoder = stock.MuseGlimmerVisionEncoder(
                    vision_config, prefix=maybe_prefix(prefix, "vision_encoder"))
                self.vision_adapter = stock.MuseGlimmerVisionAdapter(vision_config)
                self.vision_projection = nn.Linear(vision_config.adapter_dim, text_config.hidden_size, bias=False)
                # Weightless, so it commutes with the residual rotation folded into vision_projection.
                self.perception_emb_norm = (
                    stock.MuseGlimmerRMSNorm(eps=text_config.rms_norm_eps, with_scale=False)
                    if text_config.normalize_tok_embeddings else nn.Identity())
        else:
            self.vision_encoder = self.vision_adapter = None
            self.vision_projection = self.perception_emb_norm = None
        # Pad to 128 so each TP2 shard (101056 rows) fits Marlin's 64-wide tiles for the PN139 INT4 head.
        self.lm_head = ParallelLMHead(text_config.vocab_size, text_config.hidden_size, quant_config=quant_config,
                                      padding_size=128, prefix=maybe_prefix(prefix, "lm_head"))
        self.output_multiplier = text_config.output_multiplier
        self.final_logit_softcapping = text_config.final_logit_softcapping
        self.logits_processor = LogitsProcessor(text_config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors
        image_token_id = getattr(config, "image_token_id", getattr(config, "patch_token_id", 200092))
        video_token_id = getattr(config, "video_token_id", 200091)
        self.configure_mm_token_handling(text_config.vocab_size, [image_token_id, video_token_id])

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocabulary shard with Glimmer's multiplier then tanh cap (Genesis PN153)."""
        x = self.model.head_input(hidden_states)
        logits = self.lm_head.quant_method.apply(self.lm_head, x) * self.output_multiplier
        cap = self.final_logit_softcapping
        return cap * torch.tanh(logits / cap) if cap else logits

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Stock Glimmer logits (multiplier, then tanh cap) on the native head input."""
        logits = self.logits_processor(self.lm_head, self.model.head_input(hidden_states))
        if logits is None:
            return None
        logits = logits * self.output_multiplier
        cap = self.final_logit_softcapping
        return cap * torch.tanh(logits / cap) if cap else logits

    _STACKED = (
        (".self_attn.q_proj.", ".self_attn.qkvg_proj.", 0),
        (".self_attn.k_proj.", ".self_attn.qkvg_proj.", 1),
        (".self_attn.v_proj.", ".self_attn.qkvg_proj.", 2),
        (".self_attn.gate_proj.", ".self_attn.qkvg_proj.", 3),
        (".mlp.gate_proj.", ".mlp.gate_up_proj.", 0),
        (".mlp.up_proj.", ".mlp.gate_up_proj.", 1),
    )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        vision = []
        for name, w in weights:
            if name.startswith("model.language_model."):
                name = "model." + name[len("model.language_model."):]
            elif not name.startswith("lm_head."):
                vision.append((name, w))
                continue
            if name.endswith((".input_layernorm.weight", ".pre_feedforward_layernorm.weight")):
                if bool(w.ne(0).any()):
                    raise ValueError(f"[Glimmer] {name} must be folded (zeros) in a Genesis conversion")
                continue
            for src, dst, shard in self._STACKED:
                if src in name:
                    target = name.replace(src, dst)
                    p = params[target]
                    p.weight_loader(p, w, shard)
                    loaded.add(target)
                    break
            else:
                p = params[name]
                getattr(p, "weight_loader", default_weight_loader)(p, w)
                loaded.add(name)
        if vision:
            # Only the vision tensors reach this loader. The stock mapper renames them to
            # vision_encoder / vision_adapter / vision_projection.
            loader = AutoWeightsLoader(self)
            loaded |= loader.load_weights(vision, mapper=self.hf_to_vllm_mapper)
        with torch.no_grad():
            for layer in self.model.layers:
                layer.gain_attn.copy_(1 + layer.post_attention_layernorm.weight.float())
                layer.gain_mlp.copy_(1 + layer.post_feedforward_layernorm.weight.float())
            # Final gain in the native basis (plain weight-as-scale, no +1), fused with the signs of R^T.
            g = self.model.norm.weight.float()
            if not torch.isfinite(g).all() or bool((g == 1).all()):
                raise ValueError("[Glimmer] model.norm.weight must be Glimmer's real final gain")
            self.model.signs_gain.copy_(rotation_signs(g.numel()).to(g.device, torch.float32) * g)
        self._prepare_head()
        self._log_memory()
        return loaded

    def _log_memory(self) -> None:
        parts: dict[str, int] = {}
        for name, t in list(self.named_parameters()) + list(self.named_buffers()):
            if not t.is_cuda:
                continue
            key = ("layers" if ".layers." in name and name.startswith("model.") else
                   "embed" if "embed_tokens" in name else "lm_head" if name.startswith("lm_head") else
                   "vision" if name.startswith("vision") else name.split(".")[0])
            parts[key] = parts.get(key, 0) + t.numel() * t.element_size()
        gib = {k: round(v / 2 ** 30, 3) for k, v in sorted(parts.items())}
        log.warning("[Glimmer] weights per rank (GiB): %s; allocated %.2f GiB, reserved %.2f GiB", gib,
                    torch.cuda.memory_allocated() / 2 ** 30, torch.cuda.memory_reserved() / 2 ** 30)

    def _prepare_head(self) -> None:
        from vllm._genesis import lm_head_int4
        if not lm_head_int4.activo():
            return
        if not lm_head_int4.preparar(self.lm_head, "lm_head"):
            raise RuntimeError("[Glimmer] PN139 could not prepare the INT4 output head")
        self.lm_head.quant_method = lm_head_int4.Genesis_INT4_LMHead_EmbeddingMethod()

