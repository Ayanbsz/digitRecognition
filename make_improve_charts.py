# -*- coding: utf-8 -*-
"""改进组(close_mosaic=10)结果统计 + 训练曲线对比图。
只读 runs/train 下两个实验的 results.csv，输出：
  report-pics/20-improve-train.png   改进组自身训练曲线(复制官方 results.png)
  report-pics/21-improve-compare.png 基线 vs 改进 mAP 曲线对比
并在 stdout 打印回填报告所需的关键统计。
"""
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PICS = ROOT / "report-pics"
PICS.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def load(exp: str):
    csv_path = ROOT / "runs" / "train" / exp / "results.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    k_ep = k_p = k_r = k50 = k95 = None
    for k in rows[0].keys():
        kk = k.strip()
        if kk == "epoch":
            k_ep = k
        elif "precision" in kk:
            k_p = k
        elif "recall" in kk:
            k_r = k
        elif "mAP50-95" in kk:
            k95 = k
        elif "mAP50" in kk:
            k50 = k

    def col(name):
        return [float(r[name]) for r in rows]

    ep = [i + 1 for i in range(len(rows))]  # 按 1..N 轮展示
    data = {
        "epoch": ep,
        "P": col(k_p),
        "R": col(k_r),
        "mAP50": col(k50),
        "mAP5095": col(k95),
    }
    return data, csv_path


def peak(x, ep):
    i = max(range(len(x)), key=lambda j: x[j])
    return x[i], ep[i]


def main():
    base, _ = load("YOLOv5")
    imp, imp_csv = load("YOLOv5_cm10")

    print("=== 训练过程峰值 / 末轮 (results.csv, 验证集口径) ===")
    for tag, d in [("基线 close_mosaic=0", base), ("改进 close_mosaic=10", imp)]:
        p50, e50 = peak(d["mAP50"], d["epoch"])
        p95, e95 = peak(d["mAP5095"], d["epoch"])
        print(f"{tag}: 共{len(d['epoch'])}轮")
        print(f"  mAP50 峰值 {p50:.4f} @第{e50}轮; mAP50-95 峰值 {p95:.4f} @第{e95}轮")
        print(f"  末轮 P={d['P'][-1]:.4f} R={d['R'][-1]:.4f} "
              f"mAP50={d['mAP50'][-1]:.4f} mAP50-95={d['mAP5095'][-1]:.4f}")

    print("\n=== 改进组关闭 mosaic 前后 (最后10轮, 第91轮起关闭) ===")
    for turn in (89, 90, 91, 95, 100):
        i = turn - 1
        if 0 <= i < len(imp["epoch"]):
            print(f"  第{turn}轮: P={imp['P'][i]:.4f} R={imp['R'][i]:.4f} "
                  f"mAP50={imp['mAP50'][i]:.4f} mAP50-95={imp['mAP5095'][i]:.4f}")

    # 20: 复制改进组官方 results.png
    src_png = ROOT / "runs" / "train" / "YOLOv5_cm10" / "results.png"
    if src_png.exists():
        shutil.copyfile(src_png, PICS / "20-improve-train.png")
        print(f"\n已复制 {src_png.name} -> report-pics/20-improve-train.png")

    # 21: 基线 vs 改进 mAP 曲线
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
    for ax, key, title in [
        (axes[0], "mAP50", "mAP@0.5 随训练轮次变化"),
        (axes[1], "mAP5095", "mAP@0.5:0.95 随训练轮次变化"),
    ]:
        ax.plot(base["epoch"], base[key], label="基线 close_mosaic=0",
                color="#4C78A8", lw=1.6)
        ax.plot(imp["epoch"], imp[key], label="改进 close_mosaic=10",
                color="#E45756", lw=1.6)
        ax.axvline(90, color="gray", ls="--", lw=1.1)
        ax.text(89.0, ax.get_ylim()[1] * 0.97, "第91轮起\n关闭 mosaic",
                fontsize=8.5, color="#555555", va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="none", alpha=0.75))
        ax.set_xlabel("训练轮次 Epoch")
        ax.set_ylabel(title.split()[0])
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    out = PICS / "21-improve-compare.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"已生成 report-pics/21-improve-compare.png")


if __name__ == "__main__":
    main()
