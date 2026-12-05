"""Frozen MIMIR manifests (Duan et al., 2024) for the external validation of WPMIA.

Source: iamgroot42/mimir @ DATASET_REV, files cache_100_200_1000_512/{train,test}/<domain>_<split>.jsonl.
Members are Pile-train documents (train/), non-members Pile-test documents (test/). Each line is
one JSON string, already cut by MIMIR to at most 200 words. Like the dataset's loading script, we
pair line i of the member file with line i of the non-member file and cut the longer file to the
length of the shorter (PubMed Central 7-gram: 491 pairs).

The split follows simmia.benchmark.process_data for MIMIR. Python's `random`, seeded with 42,
shuffles the non-members and then the members. The first 10 of each are the prefix shots; the
rest are zipped into (non-member, member) pairs. From those pairs we draw `dev` and `eval` pairs
with our own seed. Every pair gets a random rank, so a reduced protocol can keep the lowest ranks.
The examples themselves are stored in a random order, so the sampler's strided shards mix labels.

Context window: ten full shots take about 2,900 to 3,000 tokens, more than Pythia's 2,048
positions, and the author code does not truncate. We keep T = 10 and cut every shot to its first
`shot_words` words with the authors' own `--prefix_len` rule (simmia.benchmark.get_prefix_text).
We take the largest multiple of 10 for which every sampled context fits in 2,048 tokens:
prefix + full target + 3 generated tokens. Targets are never truncated. Shots are joined with ""
as in the author code.

The manifests contain MIMIR text and stay out of git (manifests/mimir/). The lock file
records the selection and checksums.

    python -m wpmia.mimir --out manifests/mimir --lock manifests/mimir.lock.json
    python -m wpmia.mimir --filter-check-from manifests/mimir/mimir-wiki7.json --split ngram_13_0.8 \\
        --out manifests/mimir --lock manifests/mimir-filter-check.lock.json
    python -m wpmia.mimir --full-prefixes manifests/mimir/mimir-{wiki7,pmc7}.json \\
        --out manifests/mimir/full-prefixes.json
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import nltk
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from simmia.utils import word_tokenize

DATASET = "iamgroot42/mimir"
DATASET_REV = "02500d3b7cece0cb7628e939ba9fc93fdb6362ae"
TOKENIZER = ("EleutherAI/pythia-2.8b-deduped", "7d977fed8c4ce9649816af8cd5fe36a639cbe5b2")
DOMAINS = {"wiki": "wikipedia_(en)", "pmc": "pubmed_central"}
AUTHOR_SEED, NUM_SHOTS = 42, 10
CONTEXT, NEW_TOKENS = 2048, 3


def read_lines(domain, split, side):
    path = hf_hub_download(DATASET, f"cache_100_200_1000_512/{side}/{domain}_{split}.jsonl",
                           repo_type="dataset", revision=DATASET_REV)
    raw = Path(path).read_bytes()
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()], hashlib.sha256(raw).hexdigest()


def get_prefix_text(text, n_words):
    """simmia.benchmark.get_prefix_text: the first n words (\\S+ runs) joined by single spaces."""
    return " ".join(re.findall(r"\S+", text)[:n_words])


def author_split(members, nonmembers):
    """(member shots, non-member shots, pairs) with MIMIR line indices, as process_data draws them."""
    n = min(len(members), len(nonmembers))  # the loading script zips the two files
    mem, non = list(enumerate(members[:n])), list(enumerate(nonmembers[:n]))
    random.seed(AUTHOR_SEED)
    random.shuffle(non)
    non_shots, non = non[:NUM_SHOTS], non[NUM_SHOTS:]
    random.shuffle(mem)
    mem_shots, mem = mem[:NUM_SHOTS], mem[NUM_SHOTS:]
    return mem_shots, non_shots, list(zip(non, mem))


def prefixes(mem_shots, non_shots, n_words):
    cut = (lambda t: get_prefix_text(t, n_words)) if n_words else (lambda t: t)
    return {"none": "", "nonmember": "".join(cut(t) for _, t in non_shots),
            "member": "".join(cut(t) for _, t in mem_shots)}


def longest_context(tok, pre, texts):
    return max(len(tok(pre[c] + t)["input_ids"]) for c in ("nonmember", "member") for t in texts) + NEW_TOKENS


def build(split, dev_pairs, eval_pairs, seed, out, tok):
    nltk.download("punkt_tab", quiet=True)
    drawn, files = {}, {}
    for short, domain in DOMAINS.items():
        members, files[f"{short}/train"] = read_lines(domain, split, "train")
        nonmembers, files[f"{short}/test"] = read_lines(domain, split, "test")
        mem_shots, non_shots, pairs = author_split(members, nonmembers)
        rng = random.Random(f"{seed}-{short}")
        pick = rng.sample(range(len(pairs)), dev_pairs + eval_pairs)
        drawn[short] = (mem_shots, non_shots, pairs, pick)
    sampled = {s: [t for p in d[3] for _, t in d[2][p]] for s, d in drawn.items()}
    full = {s: longest_context(tok, prefixes(d[0], d[1], None), sampled[s]) for s, d in drawn.items()}
    shot_words = next(w for w in range(200, 0, -10)
                      if all(longest_context(tok, prefixes(d[0], d[1], w), sampled[s]) <= CONTEXT
                             for s, d in drawn.items()))
    lock = {"dataset": DATASET, "revision": DATASET_REV, "split": split, "files_sha256": files,
            "author_seed": AUTHOR_SEED, "num_shots": NUM_SHOTS, "pair_seed": seed, "shot_words": shot_words,
            "context_limit": CONTEXT, "longest_context_full_shots": full, "domains": {}}
    for short, (mem_shots, non_shots, pairs, pick) in drawn.items():
        pre = prefixes(mem_shots, non_shots, shot_words)
        examples = []
        for rank, p in enumerate(pick):
            for (line, text), label in zip(pairs[p], (0, 1)):
                words = word_tokenize(text)
                assert "".join(words) == text and len(words) >= 2
                examples.append({"pair": p, "rank": rank, "label": label,
                                 "split": "dev" if rank < dev_pairs else "eval", "line": line,
                                 "text": text, "words": words,
                                 "target_id": hashlib.sha256(f"{label}\0{text}".encode()).hexdigest()})
        random.Random(f"{seed}-{short}-order").shuffle(examples)
        for i, e in enumerate(examples):
            e["id"], e["author_index"] = f"mm-{short}{split.split('_')[1]}-{i:04d}", i  # seeds the sampler
        name = f"mimir-{short}{split.split('_')[1]}"
        manifest = {"dataset": DATASET, "revision": DATASET_REV, "domain": DOMAINS[short], "split": split,
                    "author_seed": AUTHOR_SEED, "num_shots": NUM_SHOTS, "shot_words": shot_words,
                    "prefixes": pre, "prefix_shots": {"member": [l for l, _ in mem_shots],
                                                      "nonmember": [l for l, _ in non_shots]},
                    "examples": examples}
        path = Path(out) / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = json.dumps(manifest, indent=1, ensure_ascii=False).encode()
        path.write_bytes(blob)
        lock["domains"][name] = {
            "manifest_sha256": hashlib.sha256(blob).hexdigest(), "pairs_available": len(pairs),
            "prefix_lines": manifest["prefix_shots"],
            "prefix_tokens": {c: len(tok(pre[c])["input_ids"]) for c in ("nonmember", "member")},
            "longest_context": longest_context(tok, pre, sampled[short]),
            "examples": [[e["id"], e["split"], e["rank"], e["label"], e["line"]] for e in examples]}
        n_dev = sum(e["split"] == "dev" for e in examples)
        print(f"{name}: {len(examples)} examples ({n_dev} dev), {len(pairs)} pairs available, "
              f"prefix tokens {lock['domains'][name]['prefix_tokens']}, longest context "
              f"{lock['domains'][name]['longest_context']} (full shots: {full[short]})")
    print(f"shot_words = {shot_words}")
    return lock


def build_filter_check(base_path, split, n, seed, out, tok):
    """Secondary manifest: non-members from a less-filtered split, for the base manifest's prefixes.

    Only these non-members are new; at analysis time they are scored against the base manifest's eval
    members, which were sampled with the same prefixes, model and seed. Candidates are the split's
    test texts absent from the base split's test file. A text whose context would not fit the
    window is skipped, never truncated."""
    base = json.loads(Path(base_path).read_text())
    nonmembers, sha = read_lines(base["domain"], split, "test")
    strict = set(read_lines(base["domain"], base["split"], "test")[0])
    cand = [(i, t) for i, t in enumerate(nonmembers) if t not in strict]
    random.Random(f"{seed}-filter-check").shuffle(cand)
    fits = lambda t: longest_context(tok, base["prefixes"], [t]) <= CONTEXT
    pick = [c for c in cand if fits(c[1])][:n]
    tag = split.split("_")[1]
    short = next(k for k, v in DOMAINS.items() if v == base["domain"])
    examples = []
    for rank, (line, text) in enumerate(pick):
        words = word_tokenize(text)
        assert "".join(words) == text and len(words) >= 2
        examples.append({"id": f"mm-{short}{tag}-{rank:04d}", "author_index": 100000 + rank, "pair": rank,
                         "rank": rank, "label": 0, "split": "eval", "line": line, "text": text, "words": words,
                         "target_id": hashlib.sha256(f"0\0{text}".encode()).hexdigest()})
    name = f"mimir-{short}{tag}"
    manifest = {"dataset": DATASET, "revision": DATASET_REV, "domain": base["domain"], "split": split,
                "members_and_prefixes_from": Path(base_path).stem, "shot_words": base["shot_words"],
                "prefixes": base["prefixes"], "prefix_shots": base["prefix_shots"], "examples": examples}
    blob = json.dumps(manifest, indent=1, ensure_ascii=False).encode()
    (Path(out) / f"{name}.json").write_bytes(blob)
    print(f"{name}: {len(examples)} non-members from {len(cand)} candidates")
    return {"split": split, "file_sha256": sha, "base": Path(base_path).stem, "seed": seed,
            "manifest_sha256": hashlib.sha256(blob).hexdigest(), "candidates": len(cand),
            "examples": [[e["id"], e["line"]] for e in examples]}


def combine(members_manifest, nonmembers_manifest):
    """Evaluation manifest for the filter check: the eval members of one manifest and the
    non-members of another, which must share its prefixes; pair i = i-th of each by rank."""
    if members_manifest["prefixes"] != nonmembers_manifest["prefixes"]:
        raise ValueError("the two manifests use different prefixes")
    mem = sorted((e for e in members_manifest["examples"] if e["label"] == 1 and e["split"] == "eval"), key=lambda e: e["rank"])
    non = sorted((e for e in nonmembers_manifest["examples"] if e["label"] == 0), key=lambda e: e["rank"])
    n = min(len(mem), len(non))
    examples = [{**e, "pair": i, "split": "eval"} for i in range(n) for e in (non[i], mem[i])]
    return {**{k: v for k, v in nonmembers_manifest.items() if k != "examples"}, "examples": examples}


def full_prefixes(manifest_paths):
    """The authors' untruncated 10-shot prefixes of each manifest, for the post hoc exact-logit
    diagnostic (experiments.exact_contrast --prefixes full). They exceed Pythia's 2,048 positions."""
    out = {}
    for path in manifest_paths:
        man = json.loads(Path(path).read_text())
        mem_shots, non_shots, _ = author_split(read_lines(man["domain"], man["split"], "train")[0],
                                               read_lines(man["domain"], man["split"], "test")[0])
        assert [l for l, _ in mem_shots] == man["prefix_shots"]["member"]
        assert [l for l, _ in non_shots] == man["prefix_shots"]["nonmember"]
        out[Path(path).stem] = prefixes(mem_shots, non_shots, None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="ngram_7_0.2")
    ap.add_argument("--dev-pairs", type=int, default=20)
    ap.add_argument("--eval-pairs", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--out", default="manifests/mimir")
    ap.add_argument("--lock")
    ap.add_argument("--combine", nargs=2, metavar=("MEMBERS", "NONMEMBERS"),
                    help="write the filter-check evaluation manifest to --out and exit")
    ap.add_argument("--filter-check-from", default=None,
                    help="base manifest: build only the secondary non-member set for --split")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--full-prefixes", nargs="+", metavar="MANIFEST",
                    help="write these manifests' untruncated prefixes to --out and exit")
    a = ap.parse_args()
    if a.full_prefixes:
        Path(a.out).write_text(json.dumps(full_prefixes(a.full_prefixes), ensure_ascii=False))
        return
    if a.combine:
        m, n = (json.loads(Path(x).read_text()) for x in a.combine)
        Path(a.out).write_text(json.dumps(combine(m, n), indent=1, ensure_ascii=False))
        return
    if not a.lock:
        ap.error("--lock is required")
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    if a.filter_check_from:
        lock = build_filter_check(a.filter_check_from, a.split, a.n, a.seed, a.out, tok)
    else:
        lock = build(a.split, a.dev_pairs, a.eval_pairs, a.seed, a.out, tok)
    Path(a.lock).write_text(json.dumps(lock, indent=1))


if __name__ == "__main__":
    main()
