"""Unigram replacement at 97M (random tokens drawn from the unigram distribution), three seeds: per seed BLiMP change, loss reduction and frequency interaction I
(last checkpoint) for replace, mask and replace_unigram, and the seed-wise difference replace_unigram - replace. Feeds the unigram-replacement rows of the main text.
Reads raw/ and aggregate/ folders (see --work, --scale-dir); writes <work>/aggregate/unigram_replacement_97m.json.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="folder holding raw/ (raw/97m/replace_unigram_s<seed>/, raw/predictions/) and aggregate/ of the unigram runs")
ap.add_argument("--scale-dir", required=True, help="folder with the none/replace/mask 97M runs and their aggregate/item_97m_*.json (raw/97m/, raw/predictions/, aggregate/)")
ap.add_argument("--item-script", required=True, help="path of the per-item analysis script (item_analysis.py) that writes aggregate/item_97m_<cond>_s<seed>.json")
ap.add_argument("--blimp", required=True, help="folder with the blimp_filtered jsonl files")
ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
args = ap.parse_args()
H = args.work
SC = args.scale_dir
SEEDS = [1337, 1338, 1339]
C = "replace_unigram"
mean = lambda v: float(np.mean(v))


def score(f):
    return float(open(f).read().split("### AVERAGE ACCURACY")[1].split()[0])


def run(d):
    m = [json.loads(l) for l in open(f"{d}/metrics.jsonl")]
    last = score(glob.glob(f"{d}/results/hf_iterlast/main/zero_shot/causal/blimp/blimp_filtered/best_temperature_report.txt")[0])
    return dict(final_loss=m[-1]["val_loss"], blimp_last=last)


# 1) per-pair interaction (unigram replacement versus none) from the per-item analysis script
for S in SEEDS:
    o = f"{H}/aggregate/item_97m_{C}_s{S}.json"
    if os.path.exists(o): continue
    P = lambda c, pt: f"{SC}/raw/predictions/97m_{c}_s{S}_{pt}_blimp.json.gz" if c == "none" else f"{H}/raw/predictions/97m_{c}_s{S}_{pt}_blimp.json.gz"
    subprocess.run([sys.executable, args.item_script, "--data", args.blimp,
                    "--train-bin", args.train_bin, "--tok", args.tok,
                    "--cond", C, "--pred"] + [f"{c}_{pt}={P(c, pt)}" for c in ["none", C] for pt in ["best", "last"]] + ["--out", o], check=True)

# 2) per-seed values
ps = {}
for S in SEEDS:
    n = run(f"{SC}/raw/97m/none_s{S}")
    v = {}
    for c, base, agg in [("replace", f"{SC}/raw/97m", f"{SC}/aggregate"), ("mask", f"{SC}/raw/97m", f"{SC}/aggregate"), (C, f"{H}/raw/97m", f"{H}/aggregate")]:
        q = run(f"{base}/{c}_s{S}")
        v[c] = dict(blimp_delta_last=q["blimp_last"] - n["blimp_last"], gain_final=n["final_loss"] - q["final_loss"], final_loss=q["final_loss"],
                    interaction_last=json.load(open(f"{agg}/item_97m_{c}_s{S}.json"))["last"]["interaction_pp"])
    v["f"] = (abs(v[C]["interaction_last"]) - abs(v["mask"]["interaction_last"])) / (abs(v["replace"]["interaction_last"]) - abs(v["mask"]["interaction_last"]))
    ps[S] = v

# 3) seed-wise differences per quantity
out = dict(per_seed=ps, unigram_minus_replace={})
for k in ["blimp_delta_last", "interaction_last"]:
    d = [ps[S][C][k] - ps[S]["replace"][k] for S in SEEDS]
    same = all(x > 0 for x in d) or all(x < 0 for x in d)
    out["unigram_minus_replace"][k] = dict(d=d, mean_abs_d=mean(np.abs(d)), mean_d=mean(d), same_sign=same)
out["means"] = {c: {k: mean([ps[S][c][k] for S in SEEDS]) for k in ps[SEEDS[0]][c]} for c in ["replace", "mask", C]}
out["f_mean"] = mean([ps[S]["f"] for S in SEEDS])
json.dump(out, open(f"{H}/aggregate/unigram_replacement_97m.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out["unigram_minus_replace"], ensure_ascii=False, indent=1, default=float))
for c, v in out["means"].items(): print(c, {k: round(x, 3) for k, x in v.items()})
for S in SEEDS: print(S, "f", round(ps[S]["f"], 2), {c: round(ps[S][c]["interaction_last"], 2) for c in ["replace", "mask", C]})
