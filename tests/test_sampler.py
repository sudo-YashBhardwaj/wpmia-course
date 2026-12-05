"""Correctness of the tree sampler against plain HF `generate` (Pythia-70M, CPU, fp32)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TopKLogitsWarper

from wpmia.sampler import build_contexts, round_seed, sample_example

ROOT = Path(__file__).resolve().parents[1]
MODEL = "EleutherAI/pythia-70m"
MANIFEST = json.loads((ROOT / "manifests/wikimia32.json").read_text())
EX = {e["id"]: e for e in MANIFEST["examples"]}


@pytest.fixture(scope="module")
def lm():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    return model, tok


def test_contexts_are_exact_author_prefixes(lm):
    _, tok = lm
    for ex_id in ["wm32-0017", "wm32-0100"]:
        words, prefix = EX[ex_id]["words"], MANIFEST["prefixes"]["member"]
        base, shared, extras = build_contexts(tok, prefix, words)
        for k, (c, e) in enumerate(zip(shared, extras), start=1):
            assert base[:c] + e == tok(prefix + "".join(words[:k]))["input_ids"]


@pytest.mark.parametrize("ex_id,cond", [("wm32-0017", "none"), ("wm32-0017", "member"), ("wm32-0008", "nonmember")])
def test_greedy_matches_generate(lm, ex_id, cond):
    """With top_k=1 sampling is greedy, so every continuation must equal `generate` run
    on that position's context alone, as simmia does. wm32-0017 has 3 positions whose
    tokenization departs from the full sequence."""
    model, tok = lm
    prefix, words = MANIFEST["prefixes"][cond], EX[ex_id]["words"]
    tokens, _ = sample_example(model, tok, prefix, words, rounds=[0], round_size=2, seeds={0: 1}, top_k=1)
    assert tokens.shape == (len(words) - 1, 2, 3)
    for k in range(1, len(words)):
        ids = tok(prefix + "".join(words[:k]), return_tensors="pt")
        ref = model.generate(**ids, do_sample=False, max_new_tokens=3, pad_token_id=tok.eos_token_id)
        ref = ref[0, ids["input_ids"].shape[1]:].tolist()
        assert tokens[k - 1, 0].tolist() == ref, f"position {k}"
        assert tokens[k - 1, 1].tolist() == ref


def test_first_token_follows_topk_distribution(lm):
    """Empirical first-token frequencies match HF's top-20 distribution at each position."""
    model, tok = lm
    words = EX["wm32-0100"]["words"][:6]
    R = 3000
    tokens, _ = sample_example(model, tok, "", words, rounds=[0], round_size=R, seeds={0: 7}, top_k=20,
                               max_batch_tokens=10**6)
    warp = TopKLogitsWarper(20)
    for k in range(1, len(words)):
        ids = tok("".join(words[:k]), return_tensors="pt")["input_ids"]
        with torch.no_grad():
            p = torch.softmax(warp(None, model(ids).logits[0, -1:].float()), -1)[0].numpy()
        emp = np.bincount(tokens[k - 1, :, 0], minlength=p.size) / R
        tv = 0.5 * np.abs(emp[: p.size] - p).sum()
        assert tv < 0.06, f"position {k}: total variation {tv:.3f}"  # sampling noise ~0.03 at R=3000


def test_second_token_follows_conditional_distribution(lm):
    """Second tokens of continuations that start with the modal first token follow
    p(. | context, first token): checks the tree mask and position ids under sampling."""
    model, tok = lm
    words = EX["wm32-0100"]["words"][:5]
    tokens, _ = sample_example(model, tok, "", words, rounds=[0], round_size=4000, seeds={0: 3}, top_k=20,
                               max_batch_tokens=10**6)
    warp = TopKLogitsWarper(20)
    k = len(words) - 1
    t = tokens[k - 1]
    first = np.bincount(t[:, 0]).argmax()
    second = t[t[:, 0] == first, 1]
    ids = tok("".join(words[:k]), return_tensors="pt")["input_ids"]
    ids = torch.cat([ids, torch.tensor([[first]])], dim=1)
    with torch.no_grad():
        p = torch.softmax(warp(None, model(ids).logits[0, -1:].float()), -1)[0].numpy()
    emp = np.bincount(second, minlength=p.size) / len(second)
    assert len(second) > 500
    assert 0.5 * np.abs(emp[: p.size] - p).sum() < 0.1


def test_rounds_do_not_depend_on_grouping(lm):
    """Rounds sampled together or one per call give the same samples (per-round seeds)."""
    model, tok = lm
    words, prefix = EX["wm32-0100"]["words"], MANIFEST["prefixes"]["nonmember"]
    seeds = {r: round_seed(0, 100, "nonmember", r) for r in range(3)}
    together, _ = sample_example(model, tok, prefix, words, [0, 1, 2], 4, seeds, 20, max_batch_tokens=10**6)
    apart = [sample_example(model, tok, prefix, words, [r], 4, seeds, 20)[0] for r in range(3)]
    assert (together == np.concatenate(apart, axis=1)).mean() > 0.98


def run_cli(tmp_path, *args):
    cmd = [sys.executable, "-m", "wpmia.sampler", "--manifest", str(tmp_path / "m.json"), "--out",
           str(tmp_path / "cache"), "--model", MODEL, "--dtype", "float32", "--device", "cpu", *args]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def test_cli_resume_extend_and_refuse_mixing(tmp_path):
    small = {**MANIFEST, "examples": [EX["wm32-0008"], EX["wm32-0009"]]}
    (tmp_path / "m.json").write_text(json.dumps(small))
    r = run_cli(tmp_path, "--targets", "10", "--conditions", "none,member")
    assert r.returncode == 0, r.stderr
    f = tmp_path / "cache" / "wm32-0008.member.npz"
    first = np.load(f)["tokens"]
    assert first.shape == (len(EX["wm32-0008"]["words"]) - 1, 10, 3)
    r = run_cli(tmp_path, "--targets", "10,20", "--conditions", "none,member")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("[wpmia] ") == 2 + 4  # header + 4 extensions + footer
    z = np.load(f)
    assert z["tokens"].shape[1] == 20 and (z["tokens"][:, :10] == first).all()
    meta = json.loads(str(z["meta"]))
    assert [x["rounds"] for x in meta["log"]] == [[0], [1]]
    r = run_cli(tmp_path, "--targets", "30", "--conditions", "member", "--top-k", "50")
    assert r.returncode != 0 and "different configuration" in r.stdout + r.stderr
