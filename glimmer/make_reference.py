"""BF16 reference for fidelity.py: top-20 next-token distribution at every held-out position.

Input: heldout-final.safetensors from convert.py (the BF16 residual after layer 51, native basis,
for the 8 held-out sequences, plus their token ids). Applies Glimmer's final RMSNorm with its plain
gain, the BF16 lm_head, the output multiplier and the tanh cap. Same output format as Genesis
entrenamiento/cuant/referencia.py: top_ids [n, L-1, K], top_lp [n, L-1, K], lp_real [n, L-1].
Usage: make_reference.py /work/target /work/fidelity-ref.npz
"""
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from weights import Target

K = 20


@torch.inference_mode()
def main(conv, out):
    d = load_file(f"{conv}/heldout-final.safetensors")
    h, ids = d["hidden"], d["ids"].long()
    cfg = json.load(open("/bf16/config.json"))
    tc = cfg.get("text_config", cfg)
    eps, mult, cap = float(tc["rms_norm_eps"]), float(tc["output_multiplier"]), tc.get("final_logit_softcapping")
    t = Target("/bf16")
    dev = torch.device("cuda")
    g = t.read("model.language_model.norm.weight", "cpu").float().to(dev)
    W = t.read("lm_head.weight", "cpu").to(dev)
    N, L, _ = h.shape
    top_ids = np.zeros((N, L - 1, K), np.int32)
    top_lp = np.zeros((N, L - 1, K), np.float16)
    lp_real = np.zeros((N, L - 1), np.float32)
    for s in range(N):
        for a in range(0, L - 1, 512):
            b = min(a + 512, L - 1)
            x = h[s, a:b].to(dev).float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g
            logits = (x.to(torch.bfloat16) @ W.T).float() * mult
            if cap:
                logits = cap * torch.tanh(logits / cap)
            lp = logits.log_softmax(-1)
            v, i = lp.topk(K, -1)
            top_ids[s, a:b] = i.cpu().numpy()
            top_lp[s, a:b] = v.half().cpu().numpy()
            lp_real[s, a:b] = lp.gather(1, ids[s, a + 1:b + 1, None].to(dev))[:, 0].cpu().numpy()
        print(f"reference {s + 1}/{N}", flush=True)
    np.savez(out, top_ids=top_ids, top_lp=top_lp, lp_real=lp_real, ids=ids.numpy().astype(np.int32))
    print("ppl_bf16", float(np.exp(-lp_real.mean())), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
