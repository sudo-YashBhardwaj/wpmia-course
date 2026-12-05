"""Measured cost of sampling from the cache metadata: GPU seconds per (text, condition) for each
M stage, queries (next-word samples) and generated tokens (up to and including eos).

    python -m experiments.costs --caches data/caches/p69b_s0/* --out results/p69b_s0/costs.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wpmia.scoring import load_caches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    caches, config = load_caches(a.caches, manifest)
    eos = 0  # GPT-NeoX <|endoftext|>
    secs, gpus = {}, set()
    queries = tokens = 0
    for (ex, cond), d in caches.items():
        for entry in d["log"]:
            m_to = (entry["rounds"][-1] + 1) * config["round_size"]
            secs.setdefault(m_to, []).append(entry["seconds"])
            gpus.add(entry["gpu"])
        t = d["tokens"]
        queries += t.shape[0] * t.shape[1]
        is_eos = t == eos
        first = np.where(is_eos.any(-1), is_eos.argmax(-1) + 1, t.shape[-1])  # tokens incl. first eos
        tokens += int(first.sum())
    stage = {m: {"mean_s": float(np.mean(v)), "n": len(v)} for m, v in sorted(secs.items())}
    cum, total = {}, 0.0
    for m, v in sorted(stage.items()):
        total += v["mean_s"]
        cum[m] = total
    res = {"config": config, "gpus": sorted(gpus), "pairs": len(caches), "queries": queries,
           "generated_tokens": tokens, "seconds_per_text_condition_by_stage": stage,
           "cumulative_seconds_per_text_condition": cum,
           "gpu_hours_total": float(sum(sum(v) for v in secs.values()) / 3600)}
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
