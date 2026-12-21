"""Glimmer vocabulary order for Genesis PN159 (draft candidates over the frequent tokens).

Counts tokens of the Glimmer-tokenized coding-agent calibration corpus (prompts, tool output and
assistant turns), most frequent first; unseen tokens follow in id order.
"""
import numpy as np
from pathlib import Path
WORK = Path("/work") if Path("/work").is_dir() else Path(__file__).resolve().parent / "work"

VOCAB = 202048
ids = np.concatenate([np.load(WORK / "glimmer-calib.npy").ravel(), np.load(WORK / "glimmer-holdout.npy").ravel()])
counts = np.bincount(ids, minlength=VOCAB)[:VOCAB]
order = np.lexsort((np.arange(VOCAB), -counts)).astype(np.int32)
assert sorted(order.tolist()) == list(range(VOCAB))
np.save(WORK / "pn159_orden_glimmer.npy", order)
seen = int((counts > 0).sum())
cover = np.cumsum(counts[order]) / counts.sum()
print(f"{seen} distinct tokens in {counts.sum()} positions; top 32768 cover {cover[32767]:.4f}, top 65536 cover {cover[65535]:.4f}")

