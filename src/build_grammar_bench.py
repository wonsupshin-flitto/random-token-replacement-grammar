"""Convert Zorro and FreqBLiMP into the jsonl format read by the BabyLM zero-shot pipeline (--task blimp).
- Zorro: odd lines are bad sentences, even lines good ones. Detach punctuation spacing and capitalize the first letter.
  There is no field name, so the pipeline uses the file name as the UID.
- FreqBLiMP: copied unchanged.
Usage: python build_grammar_bench.py --zorro ZORRO/sentences/babyberta --freqblimp FREQ/data/freqblimp --out OUT
"""
import argparse, glob, json, os, re, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--zorro", required=True)
ap.add_argument("--freqblimp", required=True)
ap.add_argument("--regimes", nargs="+", default=["head", "tail"])
ap.add_argument("--out", required=True)
a = ap.parse_args()


def norm(s):
    s = re.sub(r" ([.?!,])", r"\1", s.strip())
    return s[:1].upper() + s[1:]


def check(path):
    n = 0
    for l in open(path):
        r = json.loads(l); n += 1
        assert r["sentence_good"].strip() and r["sentence_bad"].strip() and r["sentence_good"] != r["sentence_bad"], (path, n)
    return n


counts = {}
d = os.path.join(a.out, "zorro"); os.makedirs(d, exist_ok=True)
for f in sorted(glob.glob(f"{a.zorro}/*.txt")):
    L = [x for x in open(f).read().splitlines() if x.strip()]
    assert len(L) % 2 == 0, f
    with open(os.path.join(d, os.path.basename(f)[:-4] + ".jsonl"), "w") as g:
        for i in range(0, len(L), 2):
            g.write(json.dumps({"sentence_good": norm(L[i + 1]), "sentence_bad": norm(L[i])}) + "\n")
for r in a.regimes:
    d = os.path.join(a.out, f"freqblimp_{r}"); os.makedirs(d, exist_ok=True)
    for f in sorted(glob.glob(f"{a.freqblimp}/{r}/*.jsonl")):
        shutil.copy(f, d)
for d in sorted(os.listdir(a.out)):
    fs = sorted(glob.glob(os.path.join(a.out, d, "*.jsonl")))
    counts[d] = dict(files=len(fs), pairs=sum(check(f) for f in fs))
print(json.dumps(counts))
json.dump(counts, open(os.path.join(a.out, "counts.json"), "w"), indent=1)
