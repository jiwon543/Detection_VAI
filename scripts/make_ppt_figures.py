"""PPT 발표용 그래프 3종 생성 — VAIFinalProject 실제 로그 수치 기반.

출력: VAIFinalProject/figures/ppt/*.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "figures" / "ppt"
OUT.mkdir(parents=True, exist_ok=True)

SIGNAL = "#00E59A"
AMBER = "#FFB547"
RISK = "#FF5C5C"
INK = "#1a1a1a"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc",
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 140})


# ── Fig 1. 클래스 분포 (Train instances, log scale) ───────────────
def fig_class_dist():
    # 전체 데이터셋(train+val+test) 합계 — Dataset Build Summary 기준
    data = [("car", 102837), ("traffic light", 52381), ("traffic sign", 34724),
            ("person", 13425), ("truck", 4243), ("bus", 1660),
            ("bike", 1039), ("rider", 658), ("motor", 460)]
    labels = [d[0] for d in data][::-1]
    vals = [d[1] for d in data][::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(labels, vals, color=SIGNAL, edgecolor="#0a8a63")
    ax.set_xscale("log")
    ax.set_xlabel("Object instances (total, log scale)")
    ax.set_title("Class Distribution — BDD100K + VZC (total 211,427 objects)", fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(v * 1.05, b.get_y() + b.get_height() / 2, f"{v:,}",
                va="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_class_distribution.png")
    plt.close(fig)


# ── Fig 2. 모델 비교 (mAP50 / mAP50-95, test img512) ──────────────
def fig_model_compare():
    models = ["YOLO26n", "YOLO26s", "YOLO26l", "RT-DETR-l"]
    map50 = [0.381, 0.473, 0.545, 0.566]
    map5095 = [0.208, 0.265, 0.315, 0.324]
    x = range(len(models))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar([i - w / 2 for i in x], map50, w, label="mAP@50", color=SIGNAL)
    b2 = ax.bar([i + w / 2 for i in x], map5095, w, label="mAP@50-95", color=AMBER)
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 0.65)
    ax.set_title("Model Comparison — Test set (img 512)", fontweight="bold")
    ax.legend()
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
                    f"{b.get_height():.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_model_comparison.png")
    plt.close(fig)


# ── Fig 3. Augmentation 전후 (기본 aug ON vs noAug), mAP50 ────────
def fig_aug_effect():
    groups = ["YOLO26n", "YOLO26s", "RT-DETR-l"]
    aug_on = [0.381, 0.473, 0.566]
    no_aug = [0.269, 0.338, 0.493]
    x = range(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar([i - w / 2 for i in x], no_aug, w, label="noAug", color="#888888")
    b2 = ax.bar([i + w / 2 for i in x], aug_on, w, label="Aug ON (default)", color=SIGNAL)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylabel("mAP@50")
    ax.set_ylim(0, 0.65)
    ax.set_title("Data Augmentation Effect (Ultralytics default ON vs noAug)",
                 fontweight="bold")
    ax.legend()
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008,
                    f"{b.get_height():.3f}", ha="center", fontsize=9)
    # delta annotation
    for i, (a, n) in enumerate(zip(aug_on, no_aug)):
        ax.annotate(f"+{a - n:.3f}", (i + w / 2, a + 0.04),
                    ha="center", color="#0a8a63", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_augmentation_effect.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_class_dist()
    fig_model_compare()
    fig_aug_effect()
    print("saved 3 figures to", OUT)
