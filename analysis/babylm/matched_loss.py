"""Equal-loss comparison of replace and mask: per seed, the BLiMP fast difference (replace - mask) and the change of the frequency interaction, averaged over 20 grid points
of the validation-loss range shared by the two trajectories (separately before and after each trajectory's loss minimum). Feeds tab:matched.
Reads BLiMP fast predictions from tar archives and metrics.jsonl (see --scale-dir, --g0-dir); writes one json to --save.
"""
import argparse, glob, json, os, re, tarfile, numpy as np, sentencepiece as spm, importlib.util
ap = argparse.ArgumentParser()
ap.add_argument("--scale-dir", required=True, help="folder with raw/predictions_fast/{97m,935m}_blimp_fast.tar.gz and raw/{97m,935m}/<cond>_s<seed>/metrics.jsonl")
ap.add_argument("--g0-dir", required=True, help="folder with raw/predictions_fast/*.tar.gz and raw/<cond>/metrics.jsonl (seed 1337), raw/s<seed>/<cond>/metrics.jsonl (other seeds) for 287M")
ap.add_argument("--blimp-fast", required=True, help="folder with the blimp_fast jsonl files")
ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--save", required=True, help="output json path")
a = ap.parse_args()
SEEDS = [1337, 1338, 1339]
SIZES = {
    "97m": dict(tars=[f"{a.scale_dir}/raw/predictions_fast/97m_blimp_fast.tar.gz"], prefix="97m_",
                metrics=lambda c, s: f"{a.scale_dir}/raw/97m/{c}_s{s}/metrics.jsonl"),
    "287m": dict(tars=sorted(glob.glob(f"{a.g0_dir}/raw/predictions_fast/*.tar.gz")), prefix="",
                 metrics=lambda c, s: f"{a.g0_dir}/raw/{c}/metrics.jsonl" if s == 1337 else f"{a.g0_dir}/raw/s{s}/{c}/metrics.jsonl"),
    "935m": dict(tars=[f"{a.scale_dir}/raw/predictions_fast/935m_blimp_fast.tar.gz"], prefix="935m_",
                 metrics=lambda c, s: f"{a.scale_dir}/raw/935m/{c}_s{s}/metrics.jsonl"),
}
ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=16000).astype(np.float64) + 1.0; logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)
pairs = []
for f in sorted(glob.glob(f"{a.blimp_fast}/*.jsonl")):
    for i, l in enumerate(open(f)):
        r = json.loads(l); du = float(logpi[sp.encode(r["sentence_good"])].sum() - logpi[sp.encode(r["sentence_bad"])].sum())
        pairs.append((r["UID"], i, r["sentence_good"], r["sentence_bad"], du))
uid = np.array([p[0] for p in pairs]); du = np.array([p[4] for p in pairs]); uids = sorted(set(uid))
tie = np.abs(du) < 1e-6; fb, fg = (du < 0) & ~tie, (du > 0) & ~tie
def correct(d):
    out = np.zeros(len(pairs))
    for k, (u, i, g, b, _) in enumerate(pairs):
        p = d[u]["predictions"][i]["pred"].strip(); assert p in (g.strip(), b.strip()); out[k] = p == g.strip()
    return out
# the per-phenomenon mean score is linear in the pair vector, so it applies directly to the interpolated vector
W = np.zeros(len(pairs))
for u in uids: m = uid == u; W[m] = 1.0 / (m.sum() * len(uids))
score = lambda v: 100 * float(W @ v)
inter = lambda dv: 100 * float(dv[fb].mean() - dv[fg].mean())
pat = re.compile(r"b_babylm10m_16k_(\w+?)_s(\d+)/babylm/results/hf_iter(\d+)/.*blimp_fast/predictions\.json$")

def interp(traj, x):  # traj: [(loss, vec)] sorted by loss ascending; linear interpolation at x
    L = np.array([t[0] for t in traj]); j = np.searchsorted(L, x)
    j = min(max(j, 1), len(L) - 1); w = (x - L[j - 1]) / (L[j] - L[j - 1]) if L[j] != L[j - 1] else 0.0
    return (1 - w) * traj[j - 1][1] + w * traj[j][1]

out = {"C3": {}}
for size, cfg in SIZES.items():
    C = {}
    for t in cfg["tars"]:
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                g = pat.search(m.name)
                if not g: continue
                cond = g[1][len(cfg["prefix"]):] if g[1].startswith(cfg["prefix"]) else g[1]
                if cond in ("replace", "mask"): C[(cond, int(g[2]), int(g[3]))] = correct(json.load(tf.extractfile(m)))
    c3 = {}
    for s in SEEDS:
        val = {c: {x["iter"]: x["val_loss"] for x in map(json.loads, open(cfg["metrics"](c, s))) if "val_loss" in x} for c in ("replace", "mask")}
        res = {}
        for branch in ("before_min", "after_min"):
            tr = {}
            for c in ("replace", "mask"):
                ks = sorted(k for (cc, ss, k) in C if cc == c and ss == s and k in val[c])
                kmin = min(val[c], key=val[c].get)
                ks = [k for k in ks if (k <= kmin if branch == "before_min" else k >= kmin)]
                tr[c] = sorted(((val[c][k], C[(c, s, k)]) for k in ks), key=lambda z: z[0])
            if min(len(tr["replace"]), len(tr["mask"])) < 2: res[branch] = None; continue
            lo = max(tr["replace"][0][0], tr["mask"][0][0]); hi = min(tr["replace"][-1][0], tr["mask"][-1][0])
            if hi <= lo: res[branch] = None; continue
            grid = np.linspace(lo, hi, 20)
            d = [(score(interp(tr["replace"], x)) - score(interp(tr["mask"], x)), inter(interp(tr["replace"], x) - interp(tr["mask"], x))) for x in grid]
            res[branch] = dict(loss_range=[float(lo), float(hi)], dblimp=float(np.mean([z[0] for z in d])), dinter=float(np.mean([z[1] for z in d])))
        c3[s] = res
    out["C3"][size] = c3
    for br in ("before_min", "after_min"):
        v = [c3[s][br]["dblimp"] for s in SEEDS if c3[s][br]]
        vi = [c3[s][br]["dinter"] for s in SEEDS if c3[s][br]]
        print(size, br, "dBLiMP", [round(x, 2) for x in v], "dI", [round(x, 2) for x in vi])
json.dump(out, open(a.save, "w"), indent=1, default=float)
