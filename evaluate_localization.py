# -*- coding: utf-8 -*-
"""定位精度评估：将 detect.py 导出的预测标签与人工真值标签匹配，
计算 IoU、边界框中心误差（归一化 / 像素）与宽高相对误差。

匹配规则：
- 仅在“同名图片 + 同一类别”的框之间匹配（统计类别预测正确、
  且 IoU >= 阈值的检测框的定位误差）；
- 按预测置信度从高到低贪心匹配 IoU 最大且未被占用的真值框；
- 与 Ultralytics 验证口径一致：若某个真值文件含越界类别或列数错误等
  致命格式问题，则整文件排除（corrupt），仅坐标轻微异常的行单独跳过。

注意：detect.py 的 save_txt 默认保存 5 列 `cls xc yc w h`（不含置信度），
仅当 save_conf=True 时才有第 6 列，本脚本两种格式都兼容。

用法（在 digitRecognition 目录下，先运行 python detect.py）：
    python evaluate_localization.py
改进组可指定独立目录：
    python evaluate_localization.py --pred-dir runs/detect/detect_cm10 \
        --out-dir runs/eval_cm10
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "num1to6dataset"
GT_DIR = DATA / "labels" / "test"
IMG_DIR = DATA / "images" / "test"
DEFAULT_PRED_ROOT = ROOT / "runs" / "detect"
DEFAULT_OUT_DIR = ROOT / "runs" / "eval_localization"
IOU_THRESHOLD = 0.5
NAMES = ["huoxiang1", "huoxiang2", "huoxiang3",
         "huoxiang4", "huoxiang5", "huoxiang6"]


def find_pred_dir(pred_root: Path) -> Path:
    candidates = []
    if pred_root.exists():
        for p in pred_root.rglob("labels"):
            if p.is_dir() and any(p.glob("*.txt")):
                candidates.append(p.parent)
    if not candidates:
        raise FileNotFoundError(
            f"未在 {pred_root} 下找到含 .txt 的 labels 目录，请先运行 detect.py")
    return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]


def resolve_pred_dir(pred_dir_arg: str | None) -> Path:
    """优先使用显式 --pred-dir（可指向某次 detect 输出目录或其 labels 父级）；
    否则在默认 runs/detect 下自动选最新一次输出。"""
    if pred_dir_arg:
        p = Path(pred_dir_arg)
        if not p.is_absolute():
            p = ROOT / p
        # 允许直接传 labels 目录
        if p.name == "labels" and p.is_dir():
            return p.parent
        if (p / "labels").is_dir():
            return p
        if p.is_dir() and any(p.glob("*.txt")):
            return p.parent
        raise FileNotFoundError(f"指定的预测目录无效: {p}")
    return find_pred_dir(DEFAULT_PRED_ROOT)


def load_yolo_txt(path: Path, pred: bool):
    """返回 (boxes, bad_rows, fatal)。
    fatal=True 表示存在越界类别/列数错误等应整文件排除的问题。"""
    boxes = []
    bad_rows = 0
    fatal = False
    if not path.exists():
        return boxes, bad_rows, fatal
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        ncol = len(parts)
        allowed = (5, 6) if pred else (5,)
        if ncol not in allowed:
            bad_rows += 1
            if not pred:
                fatal = True
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            bad_rows += 1
            if not pred:
                fatal = True
            continue
        cls = int(vals[0])
        xc, yc, w, h = vals[1:5]
        if not (0 <= cls < 6):
            bad_rows += 1
            if not pred:
                fatal = True
            continue
        if not all(0 <= v <= 1 for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
            # 坐标异常行：跳过该行，但不因此整文件作废
            bad_rows += 1
            continue
        conf = vals[5] if pred and ncol == 6 else 1.0
        boxes.append(dict(cls=cls, xc=xc, yc=yc, w=w, h=h, conf=conf))
    return boxes, bad_rows, fatal


def iou(a, b) -> float:
    ax1, ay1 = a["xc"] - a["w"] / 2, a["yc"] - a["h"] / 2
    ax2, ay2 = a["xc"] + a["w"] / 2, a["yc"] + a["h"] / 2
    bx1, by1 = b["xc"] - b["w"] / 2, b["yc"] - b["h"] / 2
    bx2, by2 = b["xc"] + b["w"] / 2, b["yc"] + b["h"] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def image_size(stem: str):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        f = IMG_DIR / (stem + ext)
        if f.exists():
            try:
                with Image.open(f) as im:
                    return im.size  # W, H
            except Exception:
                pass
    return 640, 480


def stats(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return dict(n=0)
    return dict(n=int(vals.size), mean=float(vals.mean()),
                median=float(np.median(vals)),
                p90=float(np.percentile(vals, 90)),
                min=float(vals.min()), max=float(vals.max()))


def main(pred_dir_arg: str | None = None, out_dir_arg: str | None = None):
    pred_dir = resolve_pred_dir(pred_dir_arg)
    pred_lbl = pred_dir / "labels"
    if out_dir_arg:
        out_dir = Path(out_dir_arg)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
    else:
        out_dir = DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total_gt = total_pred = matched = 0
    corrupt_files = coord_bad_rows = 0
    miss_examples, poor_examples, wrong_examples = [], [], []

    for gt_path in sorted(GT_DIR.glob("*.txt")):
        stem = gt_path.stem
        if stem == "classes":
            continue
        gts, gt_bad, fatal = load_yolo_txt(gt_path, pred=False)
        if fatal:
            corrupt_files += 1
            continue
        coord_bad_rows += gt_bad
        preds, _, _ = load_yolo_txt(pred_lbl / (stem + ".txt"), pred=True)

        total_gt += len(gts)
        total_pred += len(preds)
        W, H = image_size(stem)

        used_gt = set()
        for pr in sorted(preds, key=lambda b: -b["conf"]):
            best_j, best_iou = -1, IOU_THRESHOLD
            for j, gt in enumerate(gts):
                if j in used_gt or gt["cls"] != pr["cls"]:
                    continue
                v = iou(pr, gt)
                if v >= best_iou:
                    best_iou, best_j = v, j
            if best_j < 0:
                continue
            used_gt.add(best_j)
            gt = gts[best_j]
            matched += 1

            ex = abs(pr["xc"] - gt["xc"])
            ey = abs(pr["yc"] - gt["yc"])
            e_norm = float(np.hypot(ex, ey))
            e_px = float(np.hypot(ex * W, ey * H))
            w_rel = abs(pr["w"] - gt["w"]) / gt["w"] if gt["w"] > 0 else np.nan
            h_rel = abs(pr["h"] - gt["h"]) / gt["h"] if gt["h"] > 0 else np.nan
            rows.append(dict(image=stem, cls=gt["cls"], name=NAMES[gt["cls"]],
                             iou=best_iou, ex_norm=ex, ey_norm=ey,
                             center_err_norm=e_norm, center_err_px=e_px,
                             w_rel_err=w_rel, h_rel_err=h_rel, conf=pr["conf"]))
            if best_iou < 0.6 or e_px > 25:
                poor_examples.append((stem, gt["cls"], round(best_iou, 3),
                                      round(e_px, 1)))

        for j, gt in enumerate(gts):
            if j not in used_gt:
                miss_examples.append((stem, gt["cls"]))

        for pr in preds:
            hit = False
            for gt in gts:
                if gt["cls"] != pr["cls"] and iou(pr, gt) >= 0.5:
                    wrong_examples.append(
                        (stem, NAMES[gt["cls"]], NAMES[pr["cls"]],
                         round(iou(pr, gt), 3)))
                    hit = True
                    break
            if hit:
                break

    summary = {
        "pred_dir": str(pred_dir),
        "valid_gt_boxes": total_gt,
        "pred_boxes": total_pred,
        "matched_same_class_iou>=0.5": matched,
        "gt_without_match_miss": total_gt - matched,
        "corrupt_gt_files_excluded": corrupt_files,
        "bad_coord_rows_skipped": coord_bad_rows,
        "iou": stats([r["iou"] for r in rows]),
        "center_error_norm": stats([r["center_err_norm"] for r in rows]),
        "center_error_px": stats([r["center_err_px"] for r in rows]),
        "width_rel_error": stats([r["w_rel_err"] for r in rows]),
        "height_rel_error": stats([r["h_rel_err"] for r in rows]),
        "per_class": {},
        "poor_examples_top20": sorted(poor_examples, key=lambda x: x[2])[:20],
        "wrong_class_examples_top20": wrong_examples[:20],
        "miss_examples_top20": miss_examples[:20],
    }
    for c in range(6):
        sub = [r for r in rows if r["cls"] == c]
        summary["per_class"][NAMES[c]] = {
            "matched": len(sub),
            "iou_mean": float(np.mean([r["iou"] for r in sub])) if sub else None,
            "center_err_px_mean": float(np.mean([r["center_err_px"] for r in sub])) if sub else None,
        }

    csv_path = out_dir / "localization_per_box.csv"
    fields = ["image", "cls", "name", "iou", "ex_norm", "ey_norm",
              "center_err_norm", "center_err_px",
              "w_rel_err", "h_rel_err", "conf"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    (out_dir / "localization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    txt = [f"预测目录: {pred_dir}",
           f"有效真值框 {total_gt}，预测框 {total_pred}，"
           f"同类且 IoU>={IOU_THRESHOLD} 匹配 {matched}，"
           f"未匹配(漏检/定位不达标) {total_gt - matched}",
           f"整文件排除的损坏标签 {corrupt_files} 个，"
           f"坐标异常跳过行 {coord_bad_rows}"]
    for key, label in [("iou", "IoU"),
                       ("center_error_norm", "中心误差(归一化欧氏距离)"),
                       ("center_error_px", "中心误差(像素欧氏距离)"),
                       ("width_rel_error", "框宽相对误差"),
                       ("height_rel_error", "框高相对误差")]:
        s = summary[key]
        if s.get("n"):
            txt.append(
                f"{label}: 均值 {s['mean']:.4f}，中位数 {s['median']:.4f}，"
                f"P90 {s['p90']:.4f}，范围 [{s['min']:.4f}, {s['max']:.4f}] (n={s['n']})")
    txt.append("\n各类:")
    for name, s in summary["per_class"].items():
        if s["matched"]:
            txt.append(f"  {name}: n={s['matched']}, IoU均值={s['iou_mean']:.4f}, "
                       f"中心误差均值={s['center_err_px_mean']:.2f}px")
    text = "\n".join(txt)
    (out_dir / "localization_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n明细: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 预测框定位误差评估")
    parser.add_argument("--pred-dir", default=None,
                        help="某次 detect 输出目录（或其 labels 目录）；默认自动选最新")
    parser.add_argument("--out-dir", default=None,
                        help="评估结果输出目录；默认 runs/eval_localization")
    args = parser.parse_args()
    main(args.pred_dir, args.out_dir)
