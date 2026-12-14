"""Random-replacement share sweep at 97M: mix share s = 0.01, 0.025, 0.05, 0.111 plus the mask (s=0), s=0.25/0.5/0.75 and replace (s=1) runs.
Per point and seed: |I| (last checkpoint, frequency interaction against none), BLiMP change, loss reduction; also the relative position f between mask and replace.
Feeds Figure 3. Reads raw/ and aggregate/ folders (see --work, --scale-dir, --mix-dir); writes <work>/aggregate/fraction_97m.json.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="folder holding raw/ (raw/97m/<cond>_s<seed>/, raw/predictions/) and aggregate/ of the new sweep points")
ap.add_argument("--scale-dir", required=True, help="folder with the none/replace/mask 97M runs and their aggregate/item_97m_*.json (raw/97m/, raw/predictions/, aggregate/)")
ap.add_argument("--mix-dir", required=True, help="folder with the mix 0.25/0.5/0.75 97M runs (raw/97m/, aggregate/)")
ap.add_argument("--item-script", required=True, help="path of the per-item analysis script (item_analysis.py) that writes aggregate/item_97m_<cond>_s<seed>.json")
ap.add_argument("--blimp", required=True, help="folder with the blimp_filtered jsonl files")
ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
args = ap.parse_args()
H = args.work
SC = args.scale_dir
MM = args.mix_dir
SEEDS = [int(x) for x in os.environ.get("SEEDS", "1337 1338 1339").split()]
NEW = {"mix9900": 0.01, "mix9750": 0.025, "mix9500": 0.05, "mix8889": 1 / 9}
OLD = {"mask": (SC, 0.0), "mix075": (MM, 0.25), "mix050": (MM, 0.5), "mix025": (MM, 0.75), "replace": (SC, 1.0)}
mean = lambda v: float(np.mean(v))


def score(f):
    return float(open(f).read().split("### AVERAGE ACCURACY")[1].split()[0])


def run(d):
    m = [json.loads(l) for l in open(f"{d}/metrics.jsonl")]
    last = score(glob.glob(f"{d}/results/hf_iterlast/main/zero_shot/causal/blimp/blimp_filtered/best_temperature_report.txt")[0])
    return dict(final_loss=m[-1]["val_loss"], blimp_last=last)


# 1) per-pair interaction (new condition versus none) from the per-item analysis script
for C in NEW:
    for S in SEEDS:
        o = f"{H}/aggregate/item_97m_{C}_s{S}.json"
        if os.path.exists(o): continue
        P = lambda c, pt: f"{SC}/raw/predictions/97m_{c}_s{S}_{pt}_blimp.json.gz" if c == "none" else f"{H}/raw/predictions/97m_{c}_s{S}_{pt}_blimp.json.gz"
        subprocess.run([sys.executable, args.item_script, "--data", args.blimp,
                        "--train-bin", args.train_bin, "--tok", args.tok,
                        "--cond", C, "--pred"] + [f"{c}_{pt}={P(c, pt)}" for c in ["none", C] for pt in ["best", "last"]] + ["--out", o], check=True)

# 2) nine points from s = 0 to 1, three seeds
none = {S: run(f"{SC}/raw/97m/none_s{S}") for S in SEEDS}
src = {C: (H, s) for C, s in NEW.items()} | OLD
rows = {}
for C, (base, s) in sorted(src.items(), key=lambda kv: kv[1][1]):
    ps = []
    for S in SEEDS:
        q = run(f"{base}/raw/97m/{C}_s{S}")
        I = json.load(open(f"{base}/aggregate/item_97m_{C}_s{S}.json"))["last"]["interaction_pp"]
        ps.append(dict(interaction_last=I, blimp_delta_last=q["blimp_last"] - none[S]["blimp_last"],
                       gain_final=none[S]["final_loss"] - q["final_loss"], final_loss=q["final_loss"]))
    absI = mean([abs(p["interaction_last"]) for p in ps])
    rows[C] = dict(s=s, abs_interaction=absI, per_seed=dict(zip(SEEDS, ps)), **{k: mean([p[k] for p in ps]) for k in ps[0]})

# relative position between mask (0) and replace (1) within the same seed
for v in rows.values(): v["f"] = (v["abs_interaction"] - rows["mask"]["abs_interaction"]) / (rows["replace"]["abs_interaction"] - rows["mask"]["abs_interaction"])
x = np.array([rows[C]["s"] for C in rows]); y = np.array([rows[C]["gain_final"] for C in rows]); a, b = np.polyfit(x, y, 1)
r2 = float(1 - ((y - (a * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
out = dict(rows=rows, gain_linear_in_s=dict(slope=float(a), intercept=float(b), r2=r2))
json.dump(out, open(f"{H}/aggregate/fraction_97m{'' if len(SEEDS) == 3 else '_s' + '_'.join(map(str, SEEDS))}.json", "w"), indent=1, ensure_ascii=False, default=float)
print("gain R2", round(r2, 3))
for C, v in rows.items():
    print(f"{C:8s} s={v['s']:.3f} |I| {v['abs_interaction']:.2f} f {v['f']:.2f} seeds " + " ".join(f"{p['interaction_last']:+.2f}" for p in v["per_seed"].values())
          + f" | dB {v['blimp_delta_last']:+.2f} gain {v['gain_final']:.3f}")
