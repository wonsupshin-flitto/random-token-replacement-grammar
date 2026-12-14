"""Checkpoint at the lowest validation loss versus the last checkpoint: BLiMP change against none, frequency interaction I, and loss reduction,
for 97M, 287M and 935M. Feeds tab:minloss. Reads predictions.json and metrics.jsonl of each run; writes one json to --save.
"""
import argparse, glob, json, os, re, numpy as np, sentencepiece as spm
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and babylm_eval/")
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in the order given")
ap.add_argument("--save", required=True, help="output json path")
a = ap.parse_args(); B = a.base
ids=np.fromfile(f"{B}/data_bin_babylm10m_16k/train.bin",dtype=np.uint16); cnt=np.bincount(ids,minlength=16000)+1.0; lp=np.log(cnt/cnt.sum())
sp=spm.SentencePieceProcessor(model_file=f"{B}/data_bin_babylm10m_16k/tok_babylm_16k.model")
L=[]
for f in sorted(glob.glob(f"{B}/babylm_eval/strict/evaluation_data/full_eval/blimp_filtered/*.jsonl")):
    for l in open(f):
        r=json.loads(l); L.append((r["UID"],r["sentence_good"].strip(),r["sentence_bad"].strip()))
du=np.array([lp[sp.encode(g)].sum()-lp[sp.encode(b)].sum() for _,g,b in L]); keep=np.abs(du)>=1e-6; FB=du<0
def rdir(run):
    for root in a.runs:
        for c in [f"{root}/{run}", f"{root}/{run}_k5"]:
            if os.path.isdir(c): return c
    raise FileNotFoundError(run)
def load(run, pt):
    d=rdir(run); P=f"{d}/babylm/results/hf_iter{pt}/main/zero_shot/causal/blimp/blimp_filtered"
    rep=float(re.search(r"### AVERAGE ACCURACY\s+([\d.]+)", open(f"{P}/best_temperature_report.txt").read()).group(1))
    pr=json.load(open(f"{P}/predictions.json")); pos={}; o=[]
    for u,g,b in L:
        i=pos.get(u,0); pos[u]=i+1; o.append(pr[u]["predictions"][i]["pred"].strip()==g)
    V=[json.loads(l)["val_loss"] for l in open(f"{d}/metrics.jsonl") if '"val_loss"' in l]
    return rep, np.array(o,float), (min(V) if pt=="best" else V[-1])
out={}
for sc,pre in [("97m","97m_"),("287m",""),("935m","935m_")]:
    for pt in ["best","last"]:
        base={s:load(f"b_babylm10m_16k_{pre}none_s{s}",pt) for s in (1337,1338,1339)}
        for c in ["replace","mask","replace_mark"]:
            rows=[]
            for s in (1337,1338,1339):
                r=load(f"b_babylm10m_16k_{pre}{c}_s{s}",pt); n=base[s]
                rows.append((r[0]-n[0], r[1]-n[1], n[2]-r[2]))
            D=np.mean([x[1] for x in rows],0)
            I=100*(D[keep&FB].mean()-D[keep&~FB].mean())
            out[f"{sc}:{pt}:{c}"]=dict(dblimp=[x[0] for x in rows], gain=[x[2] for x in rows], I=I)
            print(sc,pt,c,"dBLiMP %.2f"%np.mean([x[0] for x in rows]),[round(x[0],2) for x in rows],"gain %.3f"%np.mean([x[2] for x in rows]),"I %.2f"%I, flush=True)
json.dump(out,open(a.save,"w"),indent=1)
