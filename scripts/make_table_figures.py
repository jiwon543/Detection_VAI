"""모델 비교 표 → 그래프 (P/R/mAP 묶음막대 + 속도-정확도 트레이드오프)."""
import os
from pathlib import Path
import matplotlib
matplotlib.rcParams["font.family"] = "Malgun Gothic"  # Windows 한글 폰트
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "ppt"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)

SIGNAL = "#00E59A"
AMBER = "#FFB547"
RISK = "#FF5C5C"
BLUE = "#4D9DE0"

MODELS = ["YOLO26n", "YOLO26s", "YOLO26l", "RT-DETR-l"]
COLORS = [SIGNAL, AMBER, RISK, BLUE]
P   = [0.575, 0.618, 0.700, 0.683]
R   = [0.356, 0.441, 0.495, 0.517]
M50 = [0.381, 0.473, 0.545, 0.566]
M95 = [0.208, 0.265, 0.315, 0.324]
INFER_MS = [2.1, 2.2, 16.8, 10.6]
FPS = [476, 455, 60, 94]
TRAIN_H = [3.4, 4.0, 8.0, 11.6]
PARAMS = [2.4, 9.95, 28, 32]


# ── Fig 4. P / R / mAP50 / mAP50-95 묶음 막대 ──────────────────
def fig_metrics_grouped():
    metrics = {"Precision": P, "Recall": R, "mAP@50": M50, "mAP@50-95": M95}
    x = np.arange(len(MODELS))
    n = len(metrics)
    w = 0.2
    mcolors = [SIGNAL, AMBER, "#2D9CDB", RISK]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, (label, vals) in enumerate(metrics.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, label=label, color=mcolors[i])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                    f"{b.get_height():.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.set_ylabel("score")
    ax.set_ylim(0, 0.78)
    ax.set_title("Detection Metrics by Model — Test set (img 512)", fontweight="bold")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_metrics_grouped.png", dpi=200)
    plt.close(fig)


# ── Fig 5. 속도-정확도 트레이드오프 (버블=파라미터) ──────────────
def fig_speed_accuracy():
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for i, m in enumerate(MODELS):
        ax.scatter(INFER_MS[i], M50[i], s=PARAMS[i] * 45,
                   color=COLORS[i], edgecolor="#222", linewidth=1.2,
                   alpha=0.85, zorder=3)
        label = f"{m}\n{M50[i]:.3f} mAP · {PARAMS[i]:.1f}M · {TRAIN_H[i]}h"
        # 오른쪽에 있는 점은 라벨을 왼쪽으로 빼서 잘림 방지
        if INFER_MS[i] > 12:
            ax.annotate(label, (INFER_MS[i], M50[i]), ha="right",
                        textcoords="offset points", xytext=(-14, 10), fontsize=9)
        else:
            ax.annotate(label, (INFER_MS[i], M50[i]), ha="left",
                        textcoords="offset points", xytext=(12, 10), fontsize=9)
    ax.set_xlabel("Inference time per image (ms, GPU @512)  →  느림")
    ax.set_ylabel("mAP@50  →  정확")
    ax.set_title("Speed–Accuracy Trade-off (버블 크기 = 파라미터 수)", fontweight="bold")
    ax.set_xlim(0, 20)
    ax.set_ylim(0.33, 0.60)
    ax.grid(alpha=0.25, zorder=0)
    # 이상적 방향 표시 (좌상단)
    ax.annotate("이상적\n(빠르고 정확)", (0.6, 0.585), fontsize=9,
                color="#0a8a63", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_speed_accuracy.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_metrics_grouped()
    fig_speed_accuracy()
    print("saved fig4_metrics_grouped.png, fig5_speed_accuracy.png ->", OUT)
