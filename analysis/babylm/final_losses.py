"""Final and lowest validation loss of every BabyLM run, collected from metrics.jsonl. Feeds the loss-reduction columns (tab:main, tab:budget).
Input: run-directory roots (--runs); output: one json mapping run name to final/min loss and iteration (--save).
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots")
ap.add_argument("--save", required=True)
a = ap.parse_args()
out = {}
for root in a.runs:
    for d in sorted(glob.glob(f"{root}/b_babylm10m_16k_*")):
        f = f"{d}/metrics.jsonl"
        if not os.path.exists(f):
            continue
        v = [json.loads(l) for l in open(f)]
        v = [x for x in v if "val_loss" in x]
        if not v:
            continue
        name = os.path.basename(d).removesuffix("_k5")
        out[name] = dict(final_iter=v[-1]["iter"], final=v[-1]["val_loss"],
                         min_iter=min(v, key=lambda x: x["val_loss"])["iter"], min=min(x["val_loss"] for x in v))
json.dump(out, open(a.save, "w"), indent=1)
print(len(out), "runs")
