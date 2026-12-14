"""L0: measure what the LM comparison needs before planning GPU time (docs/LM_COMPARISON.md §6, gate G0).

Runs in the separate `lm` environment (torch + transformers; see requirements-lm.txt), not in the main one.

    conda run -n lm python scripts/p3_bench/lm_l0.py [--model klue/roberta-base] [--train-steps 300] [--batch 32]

Measures, on real masked member speeches of the 21대 benchmark cell:
  1. KLUE tokens per character (planning assumed 0.5)
  2. MLM training throughput (tokens/s) at length 128, fp16 autocast, AdamW — the DAPT step of L1
  3. inference throughput (tokens/s) with hidden states — the occurrence-embedding step
  4. peak VRAM
→ results/bench/lm_l0.json. Gate G0: training below 7,000 tokens/s → DAPT budget T is cut from 50M to 20M tokens.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import tokcache  # noqa: E402

RES = ROOT / "results" / "bench"


def sample_texts(n, seed=0):
    meta, _, _, _ = tokcache.load()
    rows = meta.index[(meta.dae == 21) & meta.camp.isin(["con", "dem"])].to_numpy()
    pick = np.random.default_rng(seed).choice(rows, n, replace=False)
    t = tokcache.texts(meta.loc[np.sort(pick)])
    return [t[k] for k in sorted(t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="klue/roberta-base")
    ap.add_argument("--n-texts", type=int, default=20000)
    ap.add_argument("--train-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    a = ap.parse_args()
    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling

    t0 = time.time()
    texts = sample_texts(a.n_texts)
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    n_chars, n_tok = sum(map(len, texts)), sum(map(len, enc))
    print(f"{len(texts):,} speeches, {n_chars:,} chars, {n_tok:,} KLUE tokens → {n_tok / n_chars:.3f} tokens/char", flush=True)

    # pack into length-seq blocks (as DAPT would)
    flat = [i for ids in enc for i in ids + [tok.sep_token_id]]
    body = a.seq - 2
    blocks = [[tok.cls_token_id] + flat[i:i + body] + [tok.sep_token_id] for i in range(0, len(flat) - body, body)]
    coll = DataCollatorForLanguageModeling(tok, mlm_probability=0.15)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = AutoModelForMaskedLM.from_pretrained(a.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    torch.cuda.reset_peak_memory_stats()

    def batch(k):
        b = blocks[(k * a.batch) % (len(blocks) - a.batch):][:a.batch]
        x = coll([{"input_ids": ids} for ids in b])
        return {kk: v.to(dev) for kk, v in x.items()}

    warm = 30
    for k in range(a.train_steps + warm):
        if k == warm:
            torch.cuda.synchronize(); ts = time.time()
        x = batch(k)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**x).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    train_tps = a.train_steps * a.batch * a.seq / (time.time() - ts)
    train_vram = torch.cuda.max_memory_allocated() / 2**30
    print(f"train: {train_tps:,.0f} tokens/s, peak VRAM {train_vram:.2f} GB, last loss {loss.item():.3f}", flush=True)

    model.eval()
    torch.cuda.reset_peak_memory_stats()
    ib = 128
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for k in range(60):
            if k == 10:
                torch.cuda.synchronize(); ts = time.time()
            ids = torch.tensor(blocks[k * ib % (len(blocks) - ib):][:ib], device=dev)
            out = model.roberta(input_ids=ids, output_hidden_states=True)
            _ = torch.stack(out.hidden_states[-4:]).mean(0)
    torch.cuda.synchronize()
    inf_tps = 50 * ib * a.seq / (time.time() - ts)
    inf_vram = torch.cuda.max_memory_allocated() / 2**30
    print(f"inference: {inf_tps:,.0f} tokens/s, peak VRAM {inf_vram:.2f} GB", flush=True)

    import transformers
    T, T_cut = 50e6, 20e6
    res = {"model": a.model, "n_params": n_params, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "transformers": transformers.__version__, "speeches": len(texts), "chars": n_chars, "klue_tokens": n_tok,
           "tokens_per_char": round(n_tok / n_chars, 4), "seq": a.seq, "batch": a.batch, "train_steps": a.train_steps,
           "train_tokens_per_s": round(train_tps), "train_peak_vram_gb": round(train_vram, 2),
           "inference_tokens_per_s": round(inf_tps), "inference_peak_vram_gb": round(inf_vram, 2),
           "G0_pass": train_tps >= 7000, "dapt_hours_50M": round(T / train_tps / 3600, 2),
           "dapt_hours_20M": round(T_cut / train_tps / 3600, 2), "seconds": round(time.time() - t0)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "lm_l0.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
