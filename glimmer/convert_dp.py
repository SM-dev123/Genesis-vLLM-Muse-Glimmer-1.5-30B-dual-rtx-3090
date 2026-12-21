"""Layer streaming Glimmer BF16 -> rotated W4 GPTQ, data parallel over both GPUs.

Same teacher, Hessians, GPTQ, measurements and output files as convert.py. Only the placement changes:
  * convert.py runs the BF16 teacher pass of every layer on GPU 0 (72-77 s per layer) while GPU 1 solves the
    previous layer (about 15 s) and then waits.
  * Here the 256 calibration sequences are split between the GPUs and both run the teacher pass of layer i at
    the same time. Hessians are sums over tokens: GPU 1's partial sums (about 2 GB per layer) are added to GPU 0's.
  * PCIe: GPU 0 is on x16, GPU 1 on x4. GPU 0 also solves layer i - 1 (GPTQ, about 10 GB peak) while both run
    layer i, so its share of the BF16 activation stream lives in pinned host RAM and streams over x16, one
    sequence at a time (54.5 MB each way per 4,096-token sequence). GPU 1 keeps its share resident: its only
    per-layer traffic over x4 is its copy of the layer weights and its Hessians.
  * After every layer the split is rebalanced from the measured per-sequence times plus the solve's share of
    GPU 0. Moving one sequence costs 55 MB.
The two partial Hessians are summed in a different order than convert.py's single sum, so results can differ
from convert.py by float32 rounding (compare_layers.py measures it).
Usage (sandbox.sh --gpu): convert_dp.py --layers N --name NAME [--examples 256] [--gpu0 96]
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file

from convert import teacher, corpus, solve
from weights import Hessians, Target, norm

DEV = ("cuda:0", "cuda:1")
MAX_MOVE = 24


def pinned_like(x):
    out = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
    out.copy_(x)
    return out


def embed(t, ids, dev, host):
    with torch.cuda.device(dev):
        emb = t.read("model.language_model.embed_tokens.weight", dev)
        out = []
        for seq in ids:
            x = norm(emb[seq.to(dev)].float()).bfloat16()
            out.append(pinned_like(x) if host else x)
        del emb
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    return out


def part(i, t, xs, n_calib, dev, held):
    """Teacher pass of layer i over this GPU's sequences (host-resident sequences stream in and out). The first
    n_calib feed the Hessians, the rest are held-out sequences (probe peaks; the first one is the measured sample)."""
    torch.cuda.set_device(dev)
    local = i % 4 != 3
    w = t.layer(i, dev, matrices=torch.bfloat16)
    hs = Hessians()
    probe = {}
    held_in = xs[n_calib].clone().cpu() if held else None
    torch.cuda.synchronize(dev)
    start = time.monotonic()
    for j in range(len(xs)):
        host = not xs[j].is_cuda
        x = xs[j].to(dev, non_blocking=True) if host else xs[j]
        y = teacher(x, w, local, hs if j < n_calib else None, probe if j >= n_calib else None)
        if host:
            xs[j].copy_(y, non_blocking=True)
        else:
            xs[j] = y
    torch.cuda.synchronize(dev)
    seconds = time.monotonic() - start
    if held and not all(torch.isfinite(x).all() for x in xs[n_calib:]):
        raise FloatingPointError(f"layer {i}")
    del w
    return dict(hs=hs, probe=probe, held_in=held_in, held_out=xs[n_calib].clone().cpu() if held else None,
                seconds=seconds, n=len(xs))


def main(args):
    if torch.cuda.device_count() != 2:
        raise SystemExit("needs both GPUs")
    work = Path("/work")
    out = work / args.name
    if out.parent != work:
        raise ValueError("output name")
    out.mkdir(exist_ok=False)
    t = Target("/bf16", wait=True)
    ids = corpus(work, args.examples)
    t.require(["model.language_model.embed_tokens.weight"])
    n0 = args.gpu0
    # GPU 0 (pinned host RAM): calibration [0, n0) and the held-out sequences. GPU 1 (resident): [n0, examples).
    x0 = embed(t, list(ids[:n0]) + list(ids[args.examples:]), DEV[0], host=True)
    x1 = embed(t, list(ids[n0:args.examples]), DEV[1], host=False)
    held_count = len(ids) - args.examples
    manifest = {"revision": t.manifest["revision"], "examples": args.examples, "layers": [], "start": 0,
                "converter": "convert_dp.py", "preview": False}
    timing = []

    def record(result, extra):
        result.update(extra)
        manifest["layers"].append(result)
        manifest["layers"].sort(key=lambda m: m["layer"])
        (out / "measurements.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(result), flush=True)

    t_start = time.monotonic()
    with ThreadPoolExecutor(1, initializer=lambda: torch.cuda.set_device(0)) as solver, \
            ThreadPoolExecutor(2) as teachers:
        pending = None
        for i in range(args.layers):
            t.require(t.layer_keys(i))
            layer_start = time.monotonic()
            c0 = len(x0) - held_count
            f0 = teachers.submit(part, i, t, x0, c0, DEV[0], True)
            f1 = teachers.submit(part, i, t, x1, len(x1), DEV[1], False)
            r0, r1 = f0.result(), f1.result()
            teach_end = time.monotonic()
            torch.cuda.set_device(0)
            hs = r0["hs"]
            for k, v in r1["hs"].data.items():
                hs.data[k].add_(v.to(DEV[0]))
                hs.count[k] += r1["hs"].count[k]
            r1["hs"] = None
            job = dict(layer=i, local=i % 4 != 3, count=dict(hs.count), hessians=hs.data,
                       held_in=r0["held_in"], held_out=r0["held_out"], probe=r0["probe"],
                       teacher_seconds=round(max(r0["seconds"], r1["seconds"]), 1))
            del hs, r0["hs"]
            solve_s = None
            if pending is not None:
                prev, extra = pending
                res = prev.result()
                solve_s = res["solve_seconds"]
                record(res, extra)
            reduce_s = time.monotonic() - teach_end
            extra = dict(gpu0_sequences=r0["n"] - held_count, gpu1_sequences=r1["n"],
                         gpu0_teacher_s=round(r0["seconds"], 1), gpu1_teacher_s=round(r1["seconds"], 1),
                         reduce_s=round(reduce_s, 2), layer_wall_s=round(time.monotonic() - layer_start, 1))
            pending = (solver.submit(solve, job, t, out, DEV[0]), extra)
            # Rebalance: GPU 0's time includes the overlapping solve; compare per-sequence costs without it.
            solo0 = max(r0["seconds"] - (solve_s or 0.0), 0.5 * r0["seconds"]) / r0["n"]
            p1 = r1["seconds"] / r1["n"]
            total = len(x0) + len(x1)
            want0 = round((p1 * total - (solve_s or 0.0)) / (solo0 + p1))
            move = max(-MAX_MOVE, min(MAX_MOVE, want0 - len(x0)))
            if move > 0:
                for _ in range(move):
                    x0.insert(len(x0) - held_count, pinned_like(x1.pop()))
            elif move < 0:
                for _ in range(-move):
                    x1.append(x0.pop(len(x0) - held_count - 1).to(DEV[1]))
            torch.cuda.synchronize(DEV[1])
            timing.append(dict(layer=i, wall=round(time.monotonic() - layer_start, 1), moved_to_gpu0=move))
            print(f"layer {i} wall {timing[-1]['wall']} s, teacher gpu0 {r0['seconds']:.1f} s ({r0['n']} seq) "
                  f"gpu1 {r1['seconds']:.1f} s ({r1['n']} seq), moved {move:+d}", flush=True)
        if pending is not None:
            prev, extra = pending
            record(prev.result(), extra)
    total_s = time.monotonic() - t_start
    held = torch.stack([x.cpu() for x in x0[len(x0) - held_count:]])
    save_file({"hidden": held, "ids": ids[args.examples:].contiguous()}, str(out / "heldout-final.safetensors"),
              metadata={"layers": str(args.layers), "basis": "native"})
    (out / "timing.json").write_text(json.dumps(dict(total_s=round(total_s, 1), per_layer=timing), indent=2) + "\n")
    print("Converted", args.layers, "layers in", round(total_s, 1), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--examples", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--gpu0", type=int, default=96, help="calibration sequences on GPU 0 for the first layer")
    p.add_argument("--name", required=True)
    main(p.parse_args())
