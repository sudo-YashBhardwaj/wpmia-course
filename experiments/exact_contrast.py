"""Post hoc gray-box diagnostic of the gap to the paper's MIMIR results (Table 16).

For every eval text and condition (none / non-member prefix / member prefix), one forward pass
gives the exact log-probability of each scored word: the sum over the tokens that start inside
the word, as in experiments.likelihood.word_logps. Summed over words this gives L_0, L_nm and
L_m, and from them the scores LL = L_0, NP_seq = L_nm / L_0 and contrast = (L_nm − L_m) / L_0.
The contrast is the quantity WPMIA estimates by sampling.

Configurations:
- the model, given by --model and --revision;
- the prefixes: `cut` uses our manifest's shots of at most 100 words; `full` uses the
  authors' full 10-shot prefixes (manifests/mimir/full-prefixes.json), which run past
  Pythia's 2,048 positions exactly as the author code does.

No sampling and no tuning. The output is per-text sums; experiments.external_diag computes the
AUROCs.

    python -m experiments.exact_contrast --manifest manifests/mimir/mimir-wiki7.json --prefixes full \\
        --model EleutherAI/pythia-2.8b --revision 2a259cdd96a4beb1cdf467512e3904197345f6a9 --out data/diag/mimir-wiki7_full_p28b.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from wpmia.sampler import CONDITIONS


def word_sums(model, tok, prefix, words, device):
    """Summed exact log p over the scored words (k >= 1) of prefix + "".join(words)."""
    full = prefix + "".join(words)
    enc = tok(full, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]], device=device)
    with torch.no_grad():
        logits = model(ids).logits[0].float()
    lp = torch.log_softmax(logits[:-1], dim=-1).gather(1, ids[0, 1:, None])[:, 0].cpu().numpy()
    lp = np.concatenate([[np.nan], lp])  # lp[t] = log p(token t | tokens < t)
    starts = np.array([s for s, _ in enc["offset_mapping"]])
    bounds = len(prefix) + np.concatenate([[0], np.cumsum([len(w) for w in words])])
    total, missing = 0.0, 0
    for k in range(1, len(words)):
        sel = (starts >= bounds[k]) & (starts < bounds[k + 1])
        if sel.any():
            total += float(lp[sel].sum())
        else:
            missing += 1  # no token starts inside the word; counts as 0, as in experiments.likelihood
    return total, missing, len(enc["input_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prefixes", choices=["cut", "full"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    pre = manifest["prefixes"] if a.prefixes == "cut" else \
        json.loads(Path(a.manifest).with_name("full-prefixes.json").read_text())[Path(a.manifest).stem]
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16).cuda().eval()
    rows, t0 = [], time.time()
    examples = [e for e in manifest["examples"] if e["split"] == "eval"]
    for i, e in enumerate(examples):
        r = {"id": e["id"], "label": e["label"], "pair": e["pair"]}
        for c in CONDITIONS:
            r[c], r[f"missing_{c}"], r[f"tokens_{c}"] = word_sums(model, tok, pre[c], e["words"], "cuda")
        rows.append(r)
        if i % 50 == 0:
            print(f"[diag] {i}/{len(examples)} tokens(member) {r['tokens_member']} {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"manifest": Path(a.manifest).stem, "prefixes": a.prefixes, "model": a.model,
                                       "revision": a.revision, "rows": rows}))
    print(f"[diag] done {len(rows)} texts in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
