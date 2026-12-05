"""Word-level Monte Carlo sampler for WPMIA (one GPU, one shard of examples).

Same sampling distribution as `simmia.sampling.word_by_word.word_by_word_hf`. For every
target text, prefix condition and word position k ≥ 1, the context is
`prefix + "".join(words[:k])`, tokenized on its own exactly as the author code does. From
it we draw three-token continuations with top-k = 20 sampling at temperature 1, using
HF's own TopKLogitsWarper.

What differs is speed. The author code calls `generate` once per position. Here all
positions of a text share one forward pass over the full sequence: because attention is
causal, every context that is a token-prefix of the full sequence already has its
next-token logits in that pass. The few contexts whose own tokenization departs from
the full sequence (e.g. "do" before "n't") get their extra tokens in a second pass.
The sampled continuations are then evaluated as a tree over the KV cache, using an
explicit attention mask and position ids. `tests/test_sampler.py` checks the result
token-for-token against `generate` from each context.

Samples are stored in generation order, in rounds of `round_size`, each with its own seed.
Extending a cache from M = 20 to 100 therefore just appends rounds. Every
(example, condition) pair is one .npz file, written atomically, so an interrupted job
resumes at the last finished file.

    python -m wpmia.sampler --manifest manifests/wikimia32.json --out data/caches/p69b_s0/gpu0 \
        --model EleutherAI/pythia-6.9b --revision c0e3eee36dc47af0c49f361c74cfe459c09f7f23 --seed 0 \
        --targets 20,40,70,100 [--shard i --num-shards n]
"""

import argparse
import fcntl
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, TopKLogitsWarper

CONDITIONS = ("none", "nonmember", "member")
MAX_NEW_TOKENS = 3  # simmia: generate(max_new_tokens=3)


def build_contexts(tokenizer, prefix: str, words: list[str]):
    """Token ids of the full sequence, and for each position k = 1..n-1 the context
    split into (length shared with the full sequence, extra tokens of its own)."""
    base = tokenizer(prefix + "".join(words))["input_ids"]
    shared, extras = [], []
    for k in range(1, len(words)):
        ids = tokenizer(prefix + "".join(words[:k]))["input_ids"]
        c = 0
        while c < min(len(ids), len(base)) and ids[c] == base[c]:
            c += 1
        shared.append(c)  # c == len(ids): the whole context is a prefix of the full sequence
        extras.append(ids[c:])
    return base, shared, extras


def masked_forward(model, cache, tokens, positions, allowed):
    """Run `tokens` (1-D) at `positions` on top of `cache`; `allowed` [q, cache_len + q] says
    which cache entries and new tokens each new token attends to. Appends to the cache."""
    mask = torch.zeros(allowed.shape, dtype=model.dtype, device=tokens.device)
    mask.masked_fill_(~allowed, torch.finfo(model.dtype).min)
    out = model(input_ids=tokens[None], position_ids=positions[None], attention_mask=mask[None, None],
                past_key_values=cache, use_cache=True)
    return out.logits[0].float()


def round_seed(seed: int, example_index: int, condition: str, r: int) -> int:
    ss = np.random.SeedSequence([seed, example_index, CONDITIONS.index(condition), r])
    return int(ss.generate_state(1, dtype=np.uint64)[0] >> 1)


@torch.inference_mode()
def sample_example(model, tokenizer, prefix, words, rounds, round_size, seeds, top_k,
                   max_batch_tokens=2048):
    """Sample `round_size` continuations per position for each round in `rounds`.

    Returns tokens [n_pos, len(rounds) * round_size, MAX_NEW_TOKENS] (int32, generation order)
    and gray-box statistics of the full sequence (kept separate from the black-box attack)."""
    dev = model.device
    warp = TopKLogitsWarper(top_k=top_k)
    base, shared, extras = build_contexts(tokenizer, prefix, words)
    n, L = len(shared), len(base)
    shared_t = torch.tensor(shared, device=dev)
    ctx_len = torch.tensor([c + len(e) for c, e in zip(shared, extras)], device=dev)

    # 1) full sequence: KV cache, first-token logits of shared contexts, token log-likelihoods
    cache = DynamicCache()
    base_t = torch.tensor(base, device=dev)
    base_logits = model(input_ids=base_t[None], past_key_values=cache, use_cache=True).logits[0].float()
    stats = token_stats(base_logits, base_t, warp)
    first = torch.empty(n, base_logits.shape[-1], device=dev)
    has_extra = [len(e) > 0 for e in extras]
    for i in range(n):
        if not has_extra[i]:
            first[i] = base_logits[shared[i] - 1]
    del base_logits

    # 2) contexts with their own tokens: block-causal pass, one branch per context
    ext_tok = [t for e in extras for t in e]
    branch = torch.tensor([i for i, e in enumerate(extras) for _ in e], device=dev, dtype=torch.long)
    if ext_tok:
        E = len(ext_tok)
        pos = torch.tensor([shared[i] + j for i, e in enumerate(extras) for j in range(len(e))], device=dev)
        allowed = torch.zeros(E, L + E, dtype=torch.bool, device=dev)
        allowed[:, :L] = torch.arange(L, device=dev)[None] < shared_t[branch][:, None]
        same = branch[:, None] == branch[None]
        allowed[:, L:] = same & torch.ones(E, E, dtype=torch.bool, device=dev).tril()
        ext_logits = masked_forward(model, cache, torch.tensor(ext_tok, device=dev), pos, allowed)
        last = {}
        for k, b in enumerate(branch.tolist()):
            last[b] = k
        for i, k in last.items():
            first[i] = ext_logits[k]
        del ext_logits
    keep = cache.get_seq_length()
    prefix_cols = torch.zeros(n, keep, dtype=torch.bool, device=dev)
    prefix_cols[:, :L] = torch.arange(L, device=dev)[None] < shared_t[:, None]
    if ext_tok:
        prefix_cols[:, L:] = torch.arange(n, device=dev)[:, None] == branch[None]
    probs1 = torch.softmax(warp(None, first), dim=-1)
    del first

    # 3) continuations, a group of rounds at a time; each round has its own generator
    per_group = max(1, max_batch_tokens // (n * round_size))
    out = []
    for g0 in range(0, len(rounds), per_group):
        group = rounds[g0:g0 + per_group]
        gens = [torch.Generator(device=dev).manual_seed(seeds[r]) for r in group]
        G, R = len(group), round_size
        q = n * G * R
        rows_of = [torch.arange(n, device=dev)[:, None] * G * R + gi * R + torch.arange(R, device=dev)[None]
                   for gi in range(G)]  # flat row ids [n, R] of round gi; rows ordered (pos, round, sample)
        owner = torch.arange(n, device=dev).repeat_interleave(G * R)
        tok = torch.empty(q, MAX_NEW_TOKENS, dtype=torch.long, device=dev)
        for gi, gen in enumerate(gens):
            tok[rows_of[gi].flatten(), 0] = torch.multinomial(probs1, R, replacement=True, generator=gen).flatten()
        cache.crop(keep)
        for s in range(1, MAX_NEW_TOKENS):
            cols = keep + (s - 1) * q
            allowed = torch.zeros(q, cols + q, dtype=torch.bool, device=dev)
            allowed[:, :keep] = prefix_cols[owner]
            ar = torch.arange(q, device=dev)
            for t in range(s):  # own earlier continuation tokens, and itself
                allowed[ar, keep + t * q + ar] = True
            logits = masked_forward(model, cache, tok[:, s - 1], ctx_len[owner] + (s - 1), allowed)
            probs = torch.softmax(warp(None, logits), dim=-1)
            for gi, gen in enumerate(gens):
                rows = rows_of[gi].flatten()
                tok[rows, s] = torch.multinomial(probs[rows], 1, generator=gen)[:, 0]
            del logits, probs
        out.append(tok.view(n, G * R, MAX_NEW_TOKENS))
    cache.crop(0)
    tokens = torch.cat(out, dim=1)
    eos = tokenizer.eos_token_id  # finished sequences are padded with eos, as in generate
    done = torch.cumsum(tokens == eos, dim=-1) > 0
    done = torch.cat([torch.zeros_like(done[..., :1]), done[..., :-1]], dim=-1)
    tokens[done] = eos
    meta = {"base_ids": np.asarray(base, np.int32), "shared_len": np.asarray(shared, np.int32),
            "ctx_len": ctx_len.cpu().numpy().astype(np.int32)}
    return tokens.cpu().numpy().astype(np.int32), {**meta, **stats}


def token_stats(logits, ids, warp):
    """Per token t ≥ 1 of the full sequence: log p(x_t | x_<t), the same under the top-k
    sampling distribution (-inf outside the top k), and mean/std of log p over the
    vocabulary (for Min-K%++)."""
    lp = torch.log_softmax(logits[:-1], dim=-1)
    tgt = ids[1:, None]
    p = lp.exp()
    mu = (p * lp).sum(-1)
    sigma = ((p * lp * lp).sum(-1) - mu * mu).clamp_min(0).sqrt()
    lp_topk = torch.log_softmax(warp(None, logits[:-1].clone()), dim=-1).gather(1, tgt)[:, 0]
    f = lambda x: x.cpu().numpy().astype(np.float32)
    return {"logp": f(lp.gather(1, tgt)[:, 0]), "logp_topk": f(lp_topk), "mu": f(mu), "sigma": f(sigma)}


def content_hash(prefix: str, words: list[str]) -> str:
    return hashlib.sha256(json.dumps([prefix, words]).encode()).hexdigest()[:16]


def load_cache(path: Path, config: dict):
    if not path.exists():
        return None
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data.pop("meta")))
    if meta["config"] != config:
        diff = {k: (meta["config"].get(k), config.get(k)) for k in set(meta["config"]) | set(config)
                if meta["config"].get(k) != config.get(k)}
        raise SystemExit(f"{path}: cache was made with a different configuration {diff}; refusing to mix")
    return data, meta


def save_cache(path: Path, data: dict, meta: dict) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, meta=np.asarray(json.dumps(meta)), **data)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="EleutherAI/pythia-6.9b")
    ap.add_argument("--revision", default=None, help="pin a commit; recorded in every file either way")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--round-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", default="20,40,70,100", help="M levels, reached by every example in turn")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--split", default="all", choices=["all", "dev", "eval"])
    ap.add_argument("--ids", default=None, help="comma-separated example ids (overrides --split)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-batch-tokens", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    targets = [int(t) for t in a.targets.split(",")]
    if any(t % a.round_size for t in targets) or targets != sorted(targets):
        raise SystemExit("targets must be increasing multiples of --round-size")
    conditions = a.conditions.split(",")
    assert set(conditions) <= set(CONDITIONS)

    manifest = json.loads(Path(a.manifest).read_text())
    examples = manifest["examples"]
    if a.ids:
        wanted = a.ids.split(",")
        examples = [e for e in examples if e["id"] in wanted]
    elif a.split != "all":
        examples = [e for e in examples if e["split"] == a.split]
    examples = sorted(examples, key=lambda e: e["split"] != "dev")  # dev first: early checks
    mine = examples[a.shard::a.num_shards]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / f".lock-shard{a.shard}of{a.num_shards}", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another sampler holds shard {a.shard}/{a.num_shards} in {out}")

    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=getattr(torch, a.dtype))
    model.to(a.device).eval()
    commit = getattr(model.config, "_commit_hash", None)
    if a.revision and commit and a.revision != commit:
        raise SystemExit(f"asked for revision {a.revision}, loaded {commit}")
    gpu = torch.cuda.get_device_name() if a.device.startswith("cuda") else a.device
    print(f"[wpmia] host={socket.gethostname()} gpu={gpu} model={a.model}@{commit} shard={a.shard}/{a.num_shards} "
          f"examples={len(mine)} targets={targets} torch={torch.__version__} transformers={transformers.__version__}",
          flush=True)

    t_start, done_units = time.time(), 0
    total_units = len(targets) * len(mine) * len(conditions)
    for target in targets:
        for ex in mine:
            for cond in conditions:
                done_units += 1
                prefix = manifest["prefixes"][cond]
                config = {"model": a.model, "commit": commit, "dtype": a.dtype, "top_k": a.top_k,
                          "temperature": 1.0, "max_new_tokens": MAX_NEW_TOKENS, "round_size": a.round_size,
                          "seed": a.seed, "content": content_hash(prefix, ex["words"])}
                path = out / f"{ex['id']}.{cond}.npz"
                old = load_cache(path, config)
                m_done = old[0]["tokens"].shape[1] if old else 0
                if m_done >= target:
                    continue
                rounds = list(range(m_done // a.round_size, target // a.round_size))
                seeds = {r: round_seed(a.seed, ex["author_index"], cond, r) for r in rounds}
                if a.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                tokens, extra = sample_example(model, tokenizer, prefix, ex["words"], rounds, a.round_size,
                                               seeds, a.top_k, a.max_batch_tokens)
                if a.device.startswith("cuda"):
                    torch.cuda.synchronize()
                secs = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 2**30 if a.device.startswith("cuda") else 0.0
                if old:
                    data, meta = old
                    if not np.array_equal(data["base_ids"], extra["base_ids"]):
                        raise SystemExit(f"{path}: tokenization changed since the first rounds")
                    data["tokens"] = np.concatenate([data["tokens"], tokens], axis=1)
                else:
                    data, meta = {**extra, "tokens": tokens}, {"config": config, "id": ex["id"], "condition": cond,
                                                              "log": []}
                meta["log"].append({"rounds": rounds, "seconds": round(secs, 3), "peak_gib": round(peak, 2),
                                    "host": socket.gethostname(), "gpu": gpu, "time": time.strftime("%F %T")})
                save_cache(path, data, meta)
                el = time.time() - t_start
                print(f"[wpmia] {done_units}/{total_units} M={target} {ex['id']} {cond:<9} n={tokens.shape[0]} "
                      f"+{tokens.shape[1]} in {secs:.1f}s peak={peak:.1f}GiB elapsed={el/60:.1f}m", flush=True)
    print(f"[wpmia] shard {a.shard}/{a.num_shards} complete in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
