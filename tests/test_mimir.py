"""The MIMIR split and prefixes match what the author code (simmia.benchmark.process_data) builds."""

import argparse
import random

import pytest

import simmia.benchmark as bench

from wpmia.mimir import author_split, combine, get_prefix_text, prefixes


def toy(n_mem, n_non):
    members = [f"member {i} " + " ".join(f"w{i}_{j}" for j in range(30 + i % 7)) for i in range(n_mem)]
    nonmembers = [f"non {i}\n\n" + " ".join(f"v{i}_{j}" for j in range(25 + i % 5)) for i in range(n_non)]
    return members, nonmembers


def authors(members, nonmembers, prefix_len, tmp_path, monkeypatch):
    n = min(len(members), len(nonmembers))  # the dataset's loading script zips the two files
    rows = [{"input": t, "label": 1} for t in members[:n]] + [{"input": t, "label": 0} for t in nonmembers[:n]]
    monkeypatch.setattr(bench, "load_MIMIR", lambda sub, split: rows)
    args = argparse.Namespace(data="iamgroot42/mimir", sub_dataset="x", split="ngram_7_0.2",
                              num_shots=10, prefix_len=prefix_len)
    random.seed(42)  # simmia.run seeds `random` with --seed 42 before process_data
    return bench.process_data(args, str(tmp_path))


def test_split_and_prefixes_match_author_code(tmp_path, monkeypatch):
    members, nonmembers = toy(60, 47)
    full = authors(members, nonmembers, 12, tmp_path, monkeypatch)
    mem_shots, non_shots, pairs = author_split(members, nonmembers)
    ours = [(t, label) for nm, m in pairs for t, label in ((nm[1], 0), (m[1], 1))]
    assert ours == [(r["input"], r["label"]) for r in full]
    pre = prefixes(mem_shots, non_shots, 12)
    assert pre["member"] == full[0]["member_prefix"] and pre["nonmember"] == full[0]["nonmember_prefix"]
    assert all(members[i] == t for i, t in mem_shots) and all(nonmembers[i] == t for i, t in non_shots)


def test_full_shots_when_not_cut(tmp_path, monkeypatch):
    members, nonmembers = toy(30, 30)
    full = authors(members, nonmembers, -1, tmp_path, monkeypatch)
    mem_shots, non_shots, _ = author_split(members, nonmembers)
    assert prefixes(mem_shots, non_shots, None)["member"] == full[0]["member_prefix"]


def test_prefix_rule_is_the_authors():
    text = "a  b\n\nc d\te f"
    assert get_prefix_text(text, 4) == bench.get_prefix_text(text, 4) == "a b c d"


def test_combine_pairs_eval_members_with_new_nonmembers():
    pre = {"none": "", "member": "M", "nonmember": "N"}
    base = {"prefixes": pre, "examples": [{"id": f"m{i}", "label": 1, "split": s, "rank": r}
                                          for i, (s, r) in enumerate([("eval", 3), ("dev", 0), ("eval", 1)])]
            + [{"id": "x", "label": 0, "split": "eval", "rank": 2}]}
    check = {"prefixes": pre, "split": "ngram_13_0.8",
             "examples": [{"id": f"n{r}", "label": 0, "split": "eval", "rank": r} for r in (1, 0, 2)]}
    out = combine(base, check)
    assert [e["id"] for e in out["examples"]] == ["n0", "m2", "n1", "m0"]
    assert [e["pair"] for e in out["examples"]] == [0, 0, 1, 1] and out["prefixes"] == pre
    with pytest.raises(ValueError):
        combine(base, {**check, "prefixes": {**pre, "member": "other"}})
