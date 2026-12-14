"""Save per-token log-probabilities of BLiMP sentences, using the same data, tokenization and phrase mask as the
BabyLM official zero-shot pipeline.
Run with the evaluation repo (babylm-eval/strict) as the working directory:
  python dump_blimp_tokens.py --model HF_DIR --data_path evaluation_data/full_eval/blimp_filtered --out OUT.json.gz
The computation matches compute_causal_results (temperature 1); instead of sums, the token ids and
log-probabilities inside the phrase mask are stored.
"""
import argparse, gzip, json, pathlib
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM
from evaluation_pipeline.sentence_zero_shot.dataset import get_dataloader

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data_path", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--batch_size", type=int, default=64)
a = ap.parse_args()
args = argparse.Namespace(data_path=pathlib.Path(a.data_path), task="blimp", model_path_or_name=a.model, backend="causal", images_path=None,
                          image_split=None, image_template=None, revision_name=None, batch_size=a.batch_size, non_causal_batch_size=64,
                          full_sentence_scores=False, save_predictions=False)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True).to(dev).eval()
out = []
with torch.no_grad():
    for raw_sentences, sentence_dict, labels, metadatas, uids, images in get_dataloader(args):
        n = len([k for k in sentence_dict if k.endswith("attn_mask")])
        per = []
        for i in range(n):
            p = f"sentence_{i}"
            lg = model(input_ids=sentence_dict[f"{p}_inputs"].to(dev), attention_mask=sentence_dict[f"{p}_attn_mask"].to(dev))
            lg = lg[0] if isinstance(lg, tuple) else lg["logits"]
            lp = F.log_softmax(lg, dim=-1)
            tgt = sentence_dict[f"{p}_targets"].to(dev)
            tlp = torch.gather(lp, -1, tgt.unsqueeze(-1)).squeeze(-1)
            m = sentence_dict[f"{p}_phrase_mask"].to(dev).bool()
            per.append([(tgt[b][m[b]].tolist(), [round(x, 5) for x in tlp[b][m[b]].tolist()]) for b in range(tgt.size(0))])
        for b, uid in enumerate(uids):
            out.append(dict(uid=uid, label=int(labels[b]), completions=raw_sentences[b]["completions"],
                            sents=[dict(tok=per[i][b][0], lp=per[i][b][1]) for i in range(n)]))
with gzip.open(a.out, "wt") as f:
    json.dump(out, f)
print("items", len(out))
