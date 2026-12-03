"""Figures for the report (static PNG, 200 dpi)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for f in font_manager.findSystemFonts():
    if any(k in f for k in ("NotoSansCJK-Regular", "NotoSerifCJK-Regular", "malgun.ttf", "NanumGothic")):
        try:
            font_manager.fontManager.addfont(f)
        except Exception:
            pass
plt.rcParams.update({
    # Linux: Noto CJK; Windows: Malgun Gothic (covers Hangul and the Hanja used here)
    "font.family": [n for n in ("Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Noto Sans CJK JP")
                    if n in {f.name for f in font_manager.fontManager.ttflist}] + ["DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.edgecolor": "#b0b0b0", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})
TEXT, TEXT2, NULL = "#191919", "#666666", "#d9d9d9"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ERAS = ["E1", "E2", "E3", "E4", "E5", "E6"]
ERA_LBL = ["E1\n1392–1468", "E2\n1469–1567", "E3\n1567–1623", "E4\n1623–1674", "E5\n1674–1776", "E6\n1776–1863"]
METHOD_STYLE = {  # baselines recede in greys, the strongest baseline and our models carry hue
    "random": ("B0 무작위", "#bdbdbd", ":"),
    "freq": ("B1 빈도 변화", "#9e9e9e", "--"),
    "unaligned": ("B2 비정렬 SVD", "#757575", "-."),
    "ppmi_raw": ("B3 PPMI 문맥벡터", SERIES[1], "-"),
    "procrustes": ("M1 SVD+Procrustes", SERIES[2], "-"),
    "tr": ("M2 Temporal Referencing", SERIES[0], "-"),
    "tr_ln": ("M3 TR+국소이웃", SERIES[6], "-"),
    "tr_z": ("M2+z 셔플 보정", "#191919", "-"),
}


def _load(res, name):
    p = Path(res) / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def fig_senses(res, fig, word, title, fname, event=None):
    S = _load(res, "senses.json")
    if not S or word not in S:
        return
    axes = S[word]["axes"]
    n = len(axes)
    f, axs = plt.subplots(1, n, figsize=(2.55 * n, 2.7), sharey=True)
    x = np.arange(6)
    for k, (ax, (name, v)) in enumerate(zip(np.atleast_1d(axs), axes.items())):
        obs = np.array([np.nan if o is None else o for o in v["obs"]], float)
        ax.fill_between(x, v["null_lo"], v["null_hi"], color=NULL, alpha=0.7, lw=0, label="셔플 귀무 90%")
        ok = ~np.isnan(obs)
        lo, hi = np.array(v["lo"], float), np.array(v["hi"], float)
        lo, hi = np.fmin(lo, obs), np.fmax(hi, obs)
        ax.fill_between(x[ok], lo[ok], hi[ok], color=SERIES[0], alpha=0.18, lw=0, label="부분표본 90%")
        ax.plot(x[ok], obs[ok], color=SERIES[0], lw=2, marker="o", ms=4.5, label="관측")
        ax.set_title(name, color=TEXT)
        ax.set_xticks(x, [e for e in ERAS], fontsize=8.5)
        if event is not None:
            ax.axvspan(event - 0.5, event + 0.5, color=SERIES[3], alpha=0.08, lw=0)
        if k == 0:
            ax.set_ylabel("의미 축과의 코사인 유사도")
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    f.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    f.tight_layout(rect=(0, 0.07, 1, 1))
    f.savefig(Path(fig) / fname)
    plt.close(f)


def fig_synthetic(res, fig):
    R = _load(res, "synthetic.json")
    if not R:
        return
    bands = sorted({tuple(r["band"]) for r in R}, reverse=True)
    f, axs = plt.subplots(1, len(bands), figsize=(5.0 * len(bands), 3.4), sharey=True)
    for ax, band in zip(np.atleast_1d(axs), bands):
        rs = [r for r in R if tuple(r["band"]) == band]
        ps = sorted({r["p"] for r in rs})
        for m, (lbl, col, ls) in METHOD_STYLE.items():
            vals = [[r[m] for r in rs if r["p"] == p and m in r] for p in ps]
            if not all(vals):
                continue
            mu = np.array([np.mean(v) for v in vals])
            se = np.array([np.std(v) / np.sqrt(len(v)) for v in vals])
            lw = 2.2 if m.startswith("tr") or m == "procrustes" else 1.6
            ax.plot(ps, mu, color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=lbl)
            if len(vals[0]) > 1:
                ax.fill_between(ps, mu - se, mu + se, color=col, alpha=0.12, lw=0)
        ax.axhline(0.5, color="#9e9e9e", lw=0.8)
        ax.set_xlabel("주입 비율 p (후기 용례 중 다른 의미로 바뀐 비율)")
        ax.set_title(f"표적어 빈도 {band[0]}–{band[1]}회/시기", color=TEXT)
        ax.set_ylim(0.3, 1.0)
    np.atleast_1d(axs)[0].set_ylabel("변화어 판별 AUC")
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    f.tight_layout(rect=(0, 0.1, 1, 1))
    f.savefig(Path(fig) / "fig_synthetic.png")
    plt.close(f)


def fig_scaling(res, fig, full_chars=41_310_719):
    R = _load(res, "scaling.json")
    if not R:
        return
    ps = sorted({r["p"] for r in R})
    f, axs = plt.subplots(1, len(ps), figsize=(4.6 * len(ps), 3.2), sharey=True)
    for ax, p in zip(np.atleast_1d(axs), ps):
        rs = [r for r in R if r["p"] == p]
        fr = sorted({r["frac"] for r in rs})
        for m in ["freq", "ppmi_raw", "procrustes", "tr"]:
            lbl, col, ls = METHOD_STYLE[m]
            xs = [np.mean([r["chars"] for r in rs if r["frac"] == q]) for q in fr]
            ys = [np.mean([r[m] for r in rs if r["frac"] == q]) for q in fr]
            ax.plot(xs, ys, color=col, ls=ls, lw=2, marker="o", ms=4, label=lbl)
        ax.set_xscale("log")
        ax.axvline(full_chars, color=SERIES[3], lw=1.2, ls="--")
        ax.text(full_chars, 0.33, " 실록 전체(정본)\n (4,131만 자)", color=TEXT2, fontsize=7.5, ha="right")
        ax.set_xlim(None, full_chars * 1.6)
        ax.set_ylim(0.3, 1.0)
        ax.set_title(f"주입 비율 p = {p}", color=TEXT)
        ax.set_xlabel("학습 텍스트 크기 (글자, 로그축)")
    np.atleast_1d(axs)[0].set_ylabel("변화어 판별 AUC")
    np.atleast_1d(axs)[-1].legend(loc="upper left", fontsize=7.5)
    f.tight_layout()
    f.savefig(Path(fig) / "fig_scaling.png")
    plt.close(f)


def fig_noise(res, fig):
    p = Path(res) / "era_scores.npz"
    if not p.exists():
        return
    S = np.load(p, allow_pickle=True)
    null = np.load(Path(res) / "null_tr.npy")
    itos = list(S["itos"])
    C = S["counts"]
    j = 2  # E3>E4
    n = np.sqrt(C[2] * C[3])
    ok = (C[2] >= 5) & (C[3] >= 5)
    obs = S["tr_E3>E4"]
    f, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.scatter(n[ok], obs[ok], s=5, color="#bdbdbd", lw=0, label="관측 거리 (모든 글자)")
    order = np.argsort(n[ok])
    nm = null[:, j].mean(0)[ok][order]
    k = 41
    smooth = np.convolve(nm, np.ones(k) / k, mode="same")
    ax.plot(n[ok][order][k:-k], smooth[k:-k], color=SERIES[1], lw=2.2, label="셔플 귀무 평균 (잡음 바닥)")
    for w in ["淸", "倭", "服", "山", "水", "父"]:
        if w in itos:
            i = itos.index(w)
            ax.scatter([n[i]], [obs[i]], s=22, color=SERIES[0], zorder=3)
            ax.annotate(w, (n[i], obs[i]), xytext=(4, 3), textcoords="offset points", fontsize=10, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("빈도 (E3·E4 기하평균, 로그축)")
    ax.set_ylabel("E3→E4 코사인 거리 (TR)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("드문 글자일수록 '변한 것처럼' 보인다: 잡음 바닥", color=TEXT, loc="left")
    f.tight_layout()
    f.savefig(Path(fig) / "fig_noise_floor.png")
    plt.close(f)


def fig_corpus(res, fig):
    st = _load(res, "corpus_stats.json")
    mix = _load(res, "pattern_mix.json")
    if not st:
        return
    f, axs = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axs[0]
    vals = [st["chars"][e] / 1e6 for e in ERAS]
    ax.bar(range(6), vals, color=SERIES[0], width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(6), ERAS)
    ax.set_ylabel("한자 수 (백만)")
    ax.set_title("시대별 텍스트 양", color=TEXT, loc="left")
    if mix:
        ax = axs[1]
        cats = mix["cats"]
        bottom = np.zeros(6)
        cols = SERIES[:len(cats) - 1] + ["#bdbdbd"]
        for c, col in zip(cats, cols):
            v = np.array([mix["share"][e].get(c, 0) for e in ERAS]) * 100
            ax.bar(range(6), v, bottom=bottom, color=col, width=0.62, label=c, edgecolor="white", lw=1)
            bottom += v
        ax.set_xticks(range(6), ERAS)
        ax.set_ylabel("텍스트 비중 (%)")
        ax.set_title("키워드(표본틀) 구성: 시대마다 다르다 → 가중 보정", color=TEXT, loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7.5)
    f.tight_layout()
    f.savefig(Path(fig) / "fig_corpus.png")
    plt.close(f)


def fig_trajectory(res, fig, word="淸"):
    N = _load(res, "trajectory_2d.json")
    if not N or word not in N:
        return
    T = N[word]
    f, ax = plt.subplots(figsize=(6.4, 4.8))
    allx = [p["x"] for p in T["path"]] + [n["x"] for n in T["neighbours"]]
    ally = [p["y"] for p in T["path"]] + [n["y"] for n in T["neighbours"]]
    mx, my = 0.08 * (max(allx) - min(allx)), 0.08 * (max(ally) - min(ally))
    ax.set_xlim(min(allx) - mx, max(allx) + mx)
    ax.set_ylim(min(ally) - my, max(ally) + my)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for nb in T["neighbours"]:
        ax.text(nb["x"], nb["y"], nb["w"], fontsize=9, color=TEXT2, ha="center", va="center", alpha=0.9)
    xs = [p["x"] for p in T["path"]]
    ys = [p["y"] for p in T["path"]]
    for k in range(len(xs) - 1):
        ax.annotate("", xy=(xs[k + 1], ys[k + 1]), xytext=(xs[k], ys[k]),
                    arrowprops=dict(arrowstyle="-|>", color=SERIES[0], lw=1.8, shrinkA=9, shrinkB=9))
    for p_ in T["path"]:
        ax.scatter([p_["x"]], [p_["y"]], s=230, color="white", edgecolor=SERIES[0], lw=1.8, zorder=3)
        ax.text(p_["x"], p_["y"], f"{word}", fontsize=10, ha="center", va="center", color=SERIES[0], zorder=4)
        ax.annotate(p_["era"], (p_["x"], p_["y"]), xytext=(0, -13), textcoords="offset points",
                    fontsize=8, ha="center", va="top", color=TEXT, zorder=4, fontweight="bold")
    ax.set_title(f"'{word}'의 의미 궤적: 시대별 벡터(파랑)와 각 시대 최근접 이웃 5자(회색), PCA 2차원",
                 color=TEXT, loc="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(Path(fig) / f"fig_trajectory_{word}.png")
    plt.close(f)


def make_all(res, fig):
    Path(fig).mkdir(exist_ok=True)
    fig_corpus(res, fig)
    fig_senses(res, fig, "淸", "淸: '청렴·청직'의 글자에 '청나라'라는 새 의미가 생긴다 (E4 = 1623–1674, 병자호란 1636)",
               "fig_senses_qing.png", event=3)
    fig_senses(res, fig, "倭", "倭: 해적 → 전쟁 → 교린·교역", "fig_senses_wae.png")
    fig_senses(res, fig, "黨", "黨: 역모의 무리 → 붕당", "fig_senses_dang.png")
    fig_senses(res, fig, "邪", "邪: 조정의 간사함 → 이단", "fig_senses_sa.png")
    fig_synthetic(res, fig)
    fig_scaling(res, fig)
    fig_noise(res, fig)
    # fig_trajectory(res, fig, "淸")  # 2-D PCA view; kept for exploration, not in the report
