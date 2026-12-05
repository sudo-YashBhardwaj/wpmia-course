"""Fixed dataset/prefix manifest for WikiMIA, reproducing simmia.benchmark.process_data.

The authors seed Python's `random` with 42, shuffle non-members then members, take the
first 7 of each as prefix shots, and zip the rest into (non-member, member) pairs.  We
replicate that exactly (verified against the target ids in the authors' released
mechanism CSV), then split the remaining pairs into `dev` and `eval`.

Each example also stores its word list from simmia.utils.word_tokenize, so the GPU
machines need no NLTK and every machine uses identical word positions.

    python -m wpmia.manifest --length 32 --out manifests/wikimia32.json
"""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import nltk
from datasets import load_dataset

from simmia.utils import word_tokenize

AUTHOR_SEED = 42
NUM_SHOTS = 7
MECHANISM_CSV = Path("upstream/scripts_output_rebuttal/mechanism/wikimia_pythia69b_prefix_mechanism_per_target.csv")


def target_id(text: str, label: int) -> str:
    """Same hash as upstream/drawfig/compute_wikimia_pythia_prefix_mechanism.py."""
    return hashlib.sha256(f"{int(label)}\0{text}".encode("utf-8")).hexdigest()


def author_split(length: int):
    rows = load_dataset("swj0419/WikiMIA", split=f"WikiMIA_length{length}")
    members = [r["input"] for r in rows if r["label"] == 1]
    nonmembers = [r["input"] for r in rows if r["label"] == 0]
    random.seed(AUTHOR_SEED)  # transformers.set_seed(42) re-seeds `random` the same way
    random.shuffle(nonmembers)
    nonmember_shots, nonmembers = nonmembers[:NUM_SHOTS], nonmembers[NUM_SHOTS:]
    random.shuffle(members)
    member_shots, members = members[:NUM_SHOTS], members[NUM_SHOTS:]
    pairs = list(zip(nonmembers, members))  # zip drops the surplus of the larger class
    return member_shots, nonmember_shots, pairs


def build(length: int, dev_pairs: int, dev_seed: int) -> dict:
    nltk.download("punkt_tab", quiet=True)
    member_shots, nonmember_shots, pairs = author_split(length)
    dev = set(random.Random(dev_seed).sample(range(len(pairs)), dev_pairs))
    examples = []
    for p, (nm, m) in enumerate(pairs):
        for text, label in ((nm, 0), (m, 1)):
            idx = len(examples)
            words = word_tokenize(text)
            assert "".join(words) == text and len(words) >= 2
            examples.append({
                "id": f"wm{length}-{idx:04d}",
                "author_index": idx,
                "pair": p,
                "label": label,
                "split": "dev" if p in dev else "eval",
                "text": text,
                "words": words,
                "target_id": target_id(text, label),
            })
    return {
        "dataset": "swj0419/WikiMIA",
        "subset": f"WikiMIA_length{length}",
        "author_seed": AUTHOR_SEED,
        "num_shots": NUM_SHOTS,
        "dev_pairs": dev_pairs,
        "dev_seed": dev_seed,
        # simmia joins shots with "" and puts the target text right after the prefix
        "prefixes": {"none": "", "nonmember": "".join(nonmember_shots), "member": "".join(member_shots)},
        "prefix_shots": {"nonmember": nonmember_shots, "member": member_shots},
        "examples": examples,
    }


def check_against_authors(manifest: dict) -> None:
    """The authors' length-32 cache must contain exactly our 760 targets.

    (Their CSV lists them in our order rotated by 6 rows, an artifact of a resumed run;
    the same target set implies the same 14 prefix shots.)"""
    with MECHANISM_CSV.open() as f:
        theirs = [r["target_id"] for r in csv.DictReader(f)]
    ours = [e["target_id"] for e in manifest["examples"]]
    if len(ours) != len(theirs) or set(ours) != set(theirs):
        raise SystemExit(f"split differs from the authors' cache ({len(ours)} vs {len(theirs)} targets, "
                         f"{len(set(ours) & set(theirs))} shared)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=32)
    ap.add_argument("--dev-pairs", type=int, default=35)
    ap.add_argument("--dev-seed", type=int, default=20261204)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = build(a.length, a.dev_pairs, a.dev_seed)
    if a.length == 32:
        check_against_authors(manifest)
        print("split matches the authors' released length-32 cache (same 760 targets)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    n = len(manifest["examples"])
    n_dev = sum(e["split"] == "dev" for e in manifest["examples"])
    print(f"wrote {a.out}: {n} examples ({n_dev} dev, {n - n_dev} eval)")


if __name__ == "__main__":
    main()
