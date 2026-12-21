"""End-to-end vLLM 0.29.0 run of a Genesis Glimmer checkpoint: prefill, CUDA-graph decode, logprobs."""
import json
import sys

import numpy as np


def main(model, out, length=300, steps=24):
    from vllm import LLM, SamplingParams
    ids = np.load("/work/glimmer-holdout.npy")[0, :length].tolist()
    llm = LLM(model=model, tensor_parallel_size=2, dtype="float16", quantization="compressed-tensors",
              kv_cache_dtype="int8_per_token_head", attention_backend="TRITON_ATTN", block_size=128,
              max_model_len=8192, max_num_seqs=4, gpu_memory_utilization=0.35, enable_prefix_caching=False,
              disable_custom_all_reduce=True)
    sp = SamplingParams(max_tokens=steps, temperature=0.0, prompt_logprobs=5, logprobs=5, ignore_eos=True)
    res = llm.generate([{"prompt_token_ids": ids}], sp)[0]
    prompt = [None if p is None else {int(k): v.logprob for k, v in p.items()} for p in res.prompt_logprobs]
    gen = res.outputs[0]
    data = {"ids": ids, "prompt": prompt, "tokens": list(gen.token_ids),
            "logprobs": [{int(k): v.logprob for k, v in p.items()} for p in gen.logprobs]}
    with open(out, "w") as f:
        json.dump(data, f)
    print("vLLM run complete", len(prompt), "prompt positions,", len(gen.token_ids), "tokens")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

