"""GPT-2 token unigram counts of OpenWebText shards (input to restoration_probe.py and owt_regroup.py). Runs on CPU.
Each shard is counted separately and saved, so that the agreement of two shards can be used to check stability.
Output: .npz with one count vector per shard.
"""
import argparse, time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--shards", type=int, nargs="+", default=[0, 40])
ap.add_argument("--save", required=True)
ap.add_argument("--batch", type=int, default=2000)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained("gpt2")
out = {}
for s in a.shards:
    t0 = time.time()
    p = hf_hub_download("Skylion007/openwebtext", f"plain_text/train-{s:05d}-of-00080.parquet", repo_type="dataset")
    text = pq.read_table(p, columns=["text"]).column("text").to_pylist()
    c = np.zeros(50257, dtype=np.int64)
    for i in range(0, len(text), a.batch):
        ids = np.concatenate([np.asarray(x, dtype=np.int64) for x in tok(text[i:i + a.batch], add_special_tokens=False)["input_ids"]])
        c += np.bincount(ids, minlength=50257)
    out[f"shard{s}"] = c
    print(f"shard {s}: documents {len(text)} tokens {c.sum()} {time.time() - t0:.0f}s", flush=True)
np.savez(a.save, **out)
print("ALL_DONE", flush=True)
