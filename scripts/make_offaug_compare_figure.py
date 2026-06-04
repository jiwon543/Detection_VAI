"""오프라인 증강 before/after — 소수 클래스 recall (baseline vs offaug)."""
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

GRAY = "#888888"
SIGNAL = "#00E59A"

# test@512 per-class recall (baseline vs offaug) + test 인스턴스 수
CLS = ["bike", "motor", "rider"]
TEST_N = [90, 48, 58]
BASE_R = [0.209, 0.208, 0.207]
AUG_R = [0.209, 0.203, 0.242]

# overall
OV_BASE = 0.381
OV_AUG = 0.371


def main():
    x = np.arange(len(CLS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    b1 = ax.bar(x - w / 2, BASE_R, w, label="baseline (증강 전)", color=GRAY)
    b2 = ax.bar(x + w / 2, AUG_R, w, label="offaug (소수 4.6배 증강)", color=SIGNAL)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
                    f"{b.get_height():.3f}", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(test n={n})" for c, n in zip(CLS, TEST_N)], fontsize=10)
    ax.set_ylabel("Test Recall")
    ax.set_ylim(0, 0.32)
    ax.set_title("오프라인 증강 효과 — 소수 클래스 Recall (YOLO26n)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # 솔직한 해석 박스
    note = (f"overall mAP50: {OV_BASE:.3f} → {OV_AUG:.3f} (−0.010)\n"
            f"※ baseline이 이미 기본 aug ON → 추가 image-level 증강 효과 미미\n"
            f"※ test n 48~90개 → per-class 변동은 노이즈 수준")
    ax.annotate(note, (0.98, 0.97), xycoords="axes fraction", ha="right", va="top",
                fontsize=8.5, color="#444",
                bbox=dict(boxstyle="round", fc="#f3f3f3", ec="#bbb"))

    fig.tight_layout()
    fig.savefig(OUT / "fig7_offaug_compare.png", dpi=200)
    plt.close(fig)
    print("saved fig7_offaug_compare.png ->", OUT)


if __name__ == "__main__":
    main()
