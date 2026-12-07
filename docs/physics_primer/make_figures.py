"""Figures and equation images for docs/PHYSICS_PRIMER.md and the team slide deck.

Every curve here is the mean-field model of the primer, computed from its formulas, not data.
Scenario panels are labelled "가상 시뮬레이션" on the figure itself.

    python docs/physics_primer/make_figures.py     # → docs/physics_primer/fig_*.png, eq_*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 12,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "mathtext.fontset": "cm",
})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


# 1. one usage in a field: <s> = tanh h, P(+1) = (1 + tanh h)/2 = logistic(2h)
def fig_logistic():
    h = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(h, (1 + np.tanh(h)) / 2, color=BLUE, label=r"$P(s=+1)=\dfrac{e^{h}}{e^{h}+e^{-h}}$")
    ax.plot(h, np.tanh(h), color=ORANGE, label=r"$\langle s\rangle=\tanh h$")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("장 h (한쪽 뜻으로 미는 힘)")
    ax.set_ylabel("확률 / 평균")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("장이 셀수록 한쪽 뜻이 확실해진다", loc="left", color=INK)
    save(fig, "fig_logistic.png")


# 2. self-consistency m = tanh(λ m): graphical solution
def fig_selfconsistent():
    m = np.linspace(-1.2, 1.2, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(m, m, color=INK2, lw=1.2, ls="--", label="y = m")
    for lam, c in ((0.6, AQUA), (1.0, BLUE), (1.8, ORANGE)):
        ax.plot(m, np.tanh(lam * m), color=c, label=fr"$y=\tanh({lam}\,m)$")
    ms = brentq_root(1.8)
    ax.plot([0, ms, -ms], [0, ms, -ms], "o", color=INK, ms=8, zorder=5)
    ax.annotate("λ > 1: 교점 3개\n(0과 ±m*)", xy=(ms, ms), xytext=(0.15, 0.95), color=INK,
                arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_xlim(-1.2, 1.2), ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel("m (진영 평균)"), ax.set_ylabel("y")
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.set_title("자기일관 방정식 m = tanh(λm)의 해 = 두 곡선의 교점", loc="left", color=INK)
    save(fig, "fig_selfconsistent.png")


def brentq_root(lam):
    lo, hi = 1e-6, 1.0
    f = lambda x: np.tanh(lam * x) - x  # noqa: E731
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


# 3. pitchfork bifurcation
def fig_bifurcation():
    lam = np.linspace(0, 3, 300)
    ms = np.array([brentq_root(l) if l > 1 else 0.0 for l in lam])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(lam[lam <= 1], 0 * lam[lam <= 1], color=BLUE, label="안정한 해")
    ax.plot(lam[lam > 1], 0 * lam[lam > 1], color=INK2, ls="--", label="불안정한 해 (m = 0)")
    ax.plot(lam[lam > 1], ms[lam > 1], color=BLUE)
    ax.plot(lam[lam > 1], -ms[lam > 1], color=BLUE)
    approx = np.sqrt(3 * (lam - 1) / lam**3)
    sel = (lam > 1) & (lam < 1.5)
    ax.plot(lam[sel], approx[sel], color=ORANGE, lw=1.5, ls=":", label=r"근사 $m^*\approx\sqrt{3(\lambda-1)}$")
    ax.axvline(1, color=INK2, lw=0.8)
    ax.text(0.5, 0.06, "λ = 1 (문턱)", color=INK2)
    ax.set_xlabel("λ = J + K (결합 세기)"), ax.set_ylabel("m* (스스로 생긴 진영 차이)")
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.set_title("결합이 문턱을 넘으면 장 없이도 차이가 생긴다", loc="left", color=INK)
    save(fig, "fig_bifurcation.png")


# 4. susceptibility χ = 1/(1-λ)
def fig_susceptibility():
    lam = np.linspace(0, 0.95, 200)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(lam, 1 / (1 - lam), color=BLUE)
    ax.set_xlabel("λ = J + K"), ax.set_ylabel("χ = 1 / (1 - λ)")
    ax.annotate("λ → 1이면 작은 장에도\n응답이 커진다", xy=(0.9, 10), xytext=(0.35, 14), color=INK,
                arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_ylim(0, 21)
    ax.set_title("감수율: 장 1만큼에 대한 진영 차이의 응답", loc="left", color=INK)
    save(fig, "fig_susceptibility.png")


# 5. hysteresis: sweep h up then down with m <- tanh(λ m + h)
def sweep(lam, hs, m0):
    out, m = [], m0
    for h in hs:
        for _ in range(400):
            m = np.tanh(lam * m + h)
        out.append(m)
    return np.array(out)


def fig_hysteresis():
    hs = np.linspace(-0.6, 0.6, 241)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, lam, title in ((axes[0], 0.7, "λ = 0.7 (문턱 아래): 장을 그대로 따라감"),
                           (axes[1], 1.6, "λ = 1.6 (문턱 위): 히스테리시스 고리")):
        up = sweep(lam, hs, -1.0)
        down = sweep(lam, hs[::-1], 1.0)[::-1]
        ax.plot(hs, up, color=BLUE, label="장을 - 에서 + 로 올릴 때")
        ax.plot(hs, down, color=ORANGE, ls="--", label="장을 + 에서 - 로 내릴 때")
        ax.axvline(0, color=INK2, lw=0.8), ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("장 h")
        if lam > 1:
            mt = np.sqrt(1 - 1 / lam)
            hc = lam * mt - np.arctanh(mt)
            ax.annotate(f"보자력 h_c = {hc:.2f}", xy=(hc, 0), xytext=(0.22, -0.55), color=INK,
                        arrowprops=dict(arrowstyle="->", color=INK2))
    axes[0].set_ylabel("m (진영 차이)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=10)
    save(fig, "fig_hysteresis.png")


# 6. the four scenarios around a government change (mean-field, simulated)
def fig_scenarios():
    T = np.arange(-6, 13)
    cases = [
        ("① 지위의 장 우세", 0.3, 0.05, 0.5, None),
        ("② 정체성의 장 우세", 0.3, 0.5, 0.05, None),
        ("③ 두 장이 섞임 (선형 응답)", 0.3, 0.4, 0.2, None),
        ("④ 지위 우세 + 히스테리시스", 1.4, 0.0, 0.12, 6),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, (name, lam, beta, alpha, kick) in zip(axes, cases):
        m, ms = 0.0, []
        for t in T:
            h = beta + alpha if t < 0 else beta - alpha
            if kick is not None and t == kick:
                h -= 0.8                                    # an event: one strong push
            for _ in range(1 if t > -6 else 200):
                m = np.tanh(lam * m + h)
            ms.append(m)
        ax.plot(T, ms, color=BLUE, marker="o", ms=4)
        ax.axvline(-0.5, color=ORANGE, lw=1.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(name, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("교체 후 분기")
        if kick is not None:
            ax.annotate("사건(킥)", xy=(kick, ms[list(T).index(kick)]), xytext=(1.5, -0.3), color=INK,
                        fontsize=10, arrowprops=dict(arrowstyle="->", color=INK2))
    axes[0].set_ylabel("m_s (진영 간 의미 차이)")
    axes[0].text(0.2, -0.8, "정권 교체", color=ORANGE, fontsize=10)
    fig.text(0.99, -0.12, "가상 시뮬레이션 (평균장 모델, 매개변수는 예시)", ha="right", color=INK2, fontsize=10)
    save(fig, "fig_scenarios.png")


# equation images for the slides (mathtext, transparent)
EQS = {
    "eq_prob": r"$P(s=\pm1)=\dfrac{e^{\pm h}}{e^{h}+e^{-h}}\qquad \langle s\rangle=\tanh h$",
    "eq_update": r"$m_A(t+1)=\tanh\left(J\,m_A(t)-K\,m_B(t)+h_A\right)$",
    "eq_modes": r"$m_s(t+1)\approx(J+K)\,m_s(t),\qquad m_u(t+1)\approx(J-K)\,m_u(t)$",
    "eq_eigen": r"$\lambda_u=J-K\ \ \mathrm{for}\ (1,1),\qquad \lambda_s=J+K\ \ \mathrm{for}\ (1,-1)$",
    "eq_chi": r"$m=\lambda m+h\ \Rightarrow\ m=\dfrac{h}{1-\lambda}=\chi\,h$",
    "eq_fields": r"$h_p=\beta\,\eta_p+\alpha\,\eta_p\,g(t)$",
    "eq_r": r"$r=\dfrac{m_s(\mathrm{after})}{m_s(\mathrm{before})}=\dfrac{\beta-\alpha}{\beta+\alpha}$",
    "eq_loglik": r"$\log L=\sum_k\left[s_k H_k-\log(2\cosh H_k)\right]$",
    "eq_logit": r"$P(y_k=1)=\dfrac{1}{1+e^{-2H_k}},\qquad y_k=\dfrac{1+s_k}{2}$",
}


def equations():
    for name, tex in EQS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=26, color=INK)
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.06, transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    fig_logistic(), fig_selfconsistent(), fig_bifurcation(), fig_susceptibility()
    fig_hysteresis(), fig_scenarios(), equations()
    print("figures written to", OUT)
