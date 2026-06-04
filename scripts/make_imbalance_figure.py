"""클래스 불균형 ↔ recall 상관 그래프 (train 인스턴스 수 vs test recall)."""
import os
from pathlib import Path
import matplotlib
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "ppt"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)

SIGNAL = "#00E59A"
RISK = "#FF5C5C"

# baseline YOLO26n, test@512
DATA = [
    ("motor", 329, 0.208),
    ("rider", 458, 0.207),
    ("bike", 714, 0.209),
    ("bus", 1106, 0.412),
    ("truck", 2839, 0.343),
    ("person", 9178, 0.378),
    ("traffic sign", 22280, 0.367),
    ("traffic light", 31655, 0.473),
    ("car", 68976, 0.608),
]
MINORITY = {"motor", "rider", "bike"}


def main():
    names = [d[0] for d in DATA]
    x = np.array([d[1] for d in DATA], dtype=float)
    y = np.array([d[2] for d in DATA], dtype=float)
    logx = np.log10(x)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    for nm, xi, yi in DATA:
        c = RISK if nm in MINORITY else SIGNAL
        ax.scatter(xi, yi, s=160, color=c, edgecolor="#222", linewidth=1.2, zorder=3)
        dy = -16 if nm in ("rider",) else 9
        ax.annotate(nm, (xi, yi), textcoords="offset points",
                    xytext=(8, dy), fontsize=9)

    ax.set_xscale("log")
    ax.set_xlabel("Train data 수 (log scale)")
    ax.set_ylabel("Test Recall")
    ax.set_title("클래스 불균형 ↔ Recall (YOLO26n)", fontweight="bold")
    ax.grid(alpha=0.25, which="both")
    ax.set_ylim(0.15, 0.65)

    # 소수 클래스 영역 강조 주석
    ax.annotate("소수 클래스\nrecall = 0.21 (바닥)", (400, 0.235),
                color="#b3261e", fontsize=9, fontweight="bold")
    ax.annotate("car\nrecall 0.61", (40000, 0.585),
                color="#0a8a63", fontsize=9, fontweight="bold", ha="right")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=RISK,
                   markersize=10, label="소수 클래스 (motor·rider·bike)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SIGNAL,
                   markersize=10, label="그 외 클래스"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "fig6_imbalance_recall.png", dpi=200)
    plt.close(fig)
    print("saved fig6_imbalance_recall.png ->", OUT)


if __name__ == "__main__":
    main()
