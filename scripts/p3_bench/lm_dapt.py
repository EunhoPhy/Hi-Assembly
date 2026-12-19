"""L1 step 1: domain-adaptive MLM pre-training (DAPT) of klue/roberta-base on one injected benchmark corpus.

Runs in the `lm` environment (requirements-lm.txt).

    python scripts/p3_bench/lm_dapt.py --seed 0 [--tokens 50000000] [--resume]

Corpus = exactly what the count models saw: camp A speeches (untouched) + camp B speeches after injection
(data/bench/seed{S}/), masked. Speeches are shuffled (seed), tokenised (KLUE), joined with [SEP] and packed into
blocks of 128; ``--tokens`` worth of blocks are drawn at random (≈ 0.66 epoch of the cell). MLM 15 %, AdamW
lr 5e-5 with 6 % linear warm-up and linear decay, batch 32, fp16 autocast — fixed beforehand, not tuned.
2,000 held-out blocks give the MLM loss before and after.

Writes data/lm/seed{S}/dapt/ (model, gitignored: trained weights are never committed), checkpoints every 30 min
in data/lm/seed{S}/ckpt.pt (``--resume`` continues from it), and results/bench/lm_dapt_seed{S}.json with the
throughput log (thermal check, docs/LM_COMPARISON.md §6).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.bench import load_corpus  # noqa: E402

MODEL = "klue/roberta-base"
SEQ, BATCH, LR, WARMUP, MLM_P = 128, 32, 5e-5, 0.06, 0.15
N_HELDOUT = 2000
CKPT_EVERY_S = 1800


def corpus_texts(c):
    """Texts of one benchmark corpus: camp A untouched, camp B after injection."""
    ta = c.texts(c.rows_a, "A")
    tb = c.texts(c.rows_b, "B")
    return [ta[int(r)] for r in c.rows_a] + [tb[int(r)] for r in c.rows_b]


def build_blocks(texts, tok, seed):
    order = np.random.default_rng([seed, 4]).permutation(len(texts))
    body = SEQ - 2
    parts = []
    for s in range(0, len(order), 20000):
        enc = tok([texts[i] for i in order[s:s + 20000]], add_special_tokens=False)["input_ids"]
        parts.append(np.fromiter((i for ids in enc for i in ids + [tok.sep_token_id]), dtype=np.int32))
    flat = np.concatenate(parts)
    n = len(flat) // body
    blocks = np.empty((n, SEQ), dtype=np.int32)
    blocks[:, 0], blocks[:, -1] = tok.cls_token_id, tok.sep_token_id
    blocks[:, 1:-1] = flat[:n * body].reshape(n, body)
    return blocks, sum(map(len, texts))


def mlm_batch(x, tok, gen):
    """BERT masking: 15 % of non-special tokens; of those 80 % [MASK], 10 % random, 10 % unchanged."""
    labels = x.clone()
    special = (x == tok.cls_token_id) | (x == tok.sep_token_id) | (x == tok.pad_token_id)
    prob = torch.full(x.shape, MLM_P)
    prob[special] = 0
    m = torch.bernoulli(prob, generator=gen).bool()
    labels[~m] = -100
    rep = torch.bernoulli(torch.full(x.shape, 0.8), generator=gen).bool() & m
    x = x.clone()
    x[rep] = tok.mask_token_id
    rnd = torch.bernoulli(torch.full(x.shape, 0.5), generator=gen).bool() & m & ~rep
    x[rnd] = torch.randint(len(tok), x.shape, generator=gen)[rnd]
    return x, labels


def heldout_loss(model, blocks, tok, dev):
    gen = torch.Generator().manual_seed(123)
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(blocks), 64):
            x, y = mlm_batch(torch.from_numpy(blocks[s:s + 64]).long(), tok, gen)
            loss = model(input_ids=x.to(dev), labels=y.to(dev)).loss
            k = int((y != -100).sum())
            tot += loss.item() * k
            n += k
    model.train()
    return tot / n


def train(texts, out, res_f, seed, tokens=50e6, resume=False, t0=None):
    """DAPT on ``texts`` (fixed recipe above) → ``out``/dapt and the run log ``res_f``. Used by the benchmark
    (one injected corpus per seed) and by the real analysis (scripts/p4_real/dapt_real.py)."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup
    t0 = t0 or time.time()
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    blocks, n_chars = build_blocks(texts, tok, seed)
    del texts
    rng = np.random.default_rng([seed, 5])
    perm = rng.permutation(len(blocks))
    held = blocks[perm[:N_HELDOUT]]
    n_train = min(int(tokens // SEQ), len(blocks) - N_HELDOUT)
    train = blocks[perm[N_HELDOUT:N_HELDOUT + n_train]]
    steps = n_train // BATCH
    print(f"corpus {n_chars:,} chars → {len(blocks):,} blocks ({len(blocks) * SEQ / 1e6:.1f}M tokens); "
          f"train {n_train:,} blocks = {steps:,} steps; {time.time() - t0:.0f}s", flush=True)

    dev = torch.device("cuda")
    torch.manual_seed(seed)
    model = AutoModelForMaskedLM.from_pretrained(MODEL).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    gen = torch.Generator().manual_seed(seed)
    start, log = 0, []
    loss0 = heldout_loss(model, held, tok, dev)
    ck = out / "ckpt.pt"
    if resume and ck.exists():
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"]); gen.set_state(s["gen"]); start, log, loss0 = s["step"], s["log"], s["loss0"]
        print(f"resumed at step {start}", flush=True)
    print(f"held-out MLM loss before: {loss0:.4f}", flush=True)
    model.train()
    t_ck = t_win = time.time()
    run = 0.0
    for step in range(start, steps):
        x, y = mlm_batch(torch.from_numpy(train[step * BATCH:(step + 1) * BATCH]).long(), tok, gen)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x.to(dev), labels=y.to(dev)).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run += loss.item()
        if (step + 1) % 200 == 0:
            torch.cuda.synchronize()
            dt = time.time() - t_win
            log.append({"step": step + 1, "elapsed_s": round(time.time() - t0), "tokens_per_s": round(200 * BATCH * SEQ / dt),
                        "loss": round(run / 200, 4), "lr": sched.get_last_lr()[0]})
            print(f"step {step + 1:,}/{steps:,} loss {run / 200:.3f} {log[-1]['tokens_per_s']:,} tok/s", flush=True)
            run, t_win = 0.0, time.time()
        if time.time() - t_ck > CKPT_EVERY_S:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "gen": gen.get_state(), "step": step + 1, "log": log,
                        "loss0": loss0}, ck)
            t_ck = time.time()
    loss1 = heldout_loss(model, held, tok, dev)
    model.save_pretrained(out / "dapt")
    tok.save_pretrained(out / "dapt")
    if ck.exists():
        ck.unlink()
    tps = [r["tokens_per_s"] for r in log]
    q = max(1, len(tps) // 4)
    res = {"seed": seed, "model": MODEL, "corpus_chars": n_chars, "blocks": len(blocks), "train_blocks": n_train,
           "train_tokens": n_train * SEQ, "epochs": round(n_train / (len(blocks) - N_HELDOUT), 3), "steps": steps,
           "lr": LR, "batch": BATCH, "seq": SEQ, "heldout_loss_before": round(loss0, 4), "heldout_loss_after": round(loss1, 4),
           "tokens_per_s_first_quarter": round(float(np.mean(tps[:q]))) if tps else None,
           "tokens_per_s_last_quarter": round(float(np.mean(tps[-q:]))) if tps else None,
           "hours": round((time.time() - t0) / 3600, 2), "log": log}
    res_f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"held-out loss {loss0:.4f} → {loss1:.4f}; {res['hours']} h → {out / 'dapt'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    train(corpus_texts(load_corpus(a.seed)), ROOT / "data" / "lm" / f"seed{a.seed}",
          ROOT / "results" / "bench" / f"lm_dapt_seed{a.seed}.json", a.seed, a.tokens, a.resume, t0)


if __name__ == "__main__":
    main()
