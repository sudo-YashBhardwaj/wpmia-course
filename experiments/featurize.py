"""Decode, embed and compare every cached sample once; all analyses then read the result.

    python -m experiments.featurize --caches data/caches/p69b/* --m 100 --out data/features/p69b_m100.npz
"""

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from wpmia.sampler import CONDITIONS
from wpmia.scoring import complete_examples, featurize, load_caches, minilm_embedder, save_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    t = time.time()
    caches, config = load_caches(a.caches, manifest)
    examples = complete_examples(caches, manifest, CONDITIONS, a.m)
    if a.split != "all":
        examples = [e for e in examples if e["split"] == a.split]
    print(f"{len(caches)} cache files, config {config}; {len(examples)} examples complete at M={a.m}")
    if not examples:
        raise SystemExit("nothing to featurize")
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["commit"])
    feats = featurize(caches, examples, a.m, tok, minilm_embedder())
    feats["config"] = json.dumps(config)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_features(a.out, feats)
    print(f"wrote {a.out}: {feats['offsets'][-1]} positions, {len(feats['words'])} distinct words, "
          f"{len(feats['text_vocab'])} distinct continuations, {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
