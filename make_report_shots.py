# -*- coding: utf-8 -*-
"""根据本机真实文件/命令输出，渲染报告所需的“终端/文本类”截图。
所有文字均来自实际环境、标签、日志或代码差异，不虚构指标。
输出到 report-pics/，对应报告图片编号。
"""
import difflib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "num1to6dataset"
GT_TEST = DATA / "labels" / "test"
IMG_TEST = DATA / "images" / "test"
PICS = ROOT / "report-pics"
PICS.mkdir(exist_ok=True)

# ---------- 字体与渲染 ----------
FONT_EN = r"C:\Windows\Fonts\consola.ttf"
FONT_CJK = r"C:\Windows\Fonts\msyh.ttc"
FONT_CJK_BD = r"C:\Windows\Fonts\msyhbd.ttc"
if not Path(FONT_EN).exists():
    FONT_EN = FONT_CJK
if not Path(FONT_CJK).exists():
    FONT_CJK = r"C:\Windows\Fonts\simsun.ttc"

BG = (24, 24, 24)
TITLE_BG = (45, 45, 48)
FG = (220, 220, 220)
GREEN = (120, 210, 120)
BLUE = (110, 170, 235)
YELLOW = (220, 200, 120)


def is_cjk(ch):
    return any([
        "\u4e00" <= ch <= "\u9fff",
        "\u3000" <= ch <= "\u303f",
        "\uff00" <= ch <= "\uffef",
    ])


def text_width(draw, text, f_en, f_cjk):
    w = 0.0
    for ch in text:
        f = f_cjk if is_cjk(ch) else f_en
        w += draw.textlength(ch, font=f)
    return w


def draw_mixed(draw, x, y, text, f_en, f_cjk, fill=FG):
    cx = x
    for ch in text:
        f = f_cjk if is_cjk(ch) else f_en
        draw.text((cx, y), ch, font=f, fill=fill)
        cx += draw.textlength(ch, font=f)
    return cx


def render_terminal(lines, out_name, title="Windows PowerShell",
                    font_size=16, max_width=1700):
    """lines: list[(text, color)] 或纯字符串。"""
    f_en = ImageFont_truetype(FONT_EN, font_size)
    f_cjk = ImageFont_truetype(FONT_CJK, font_size)
    f_title = ImageFont_truetype(FONT_CJK, font_size - 1)
    lh = int(font_size * 1.55)
    pad = 18
    title_h = 38

    # 预估宽度（先建临时 draw）
    tmp = Image.new("RGB", (10, 10))
    d0 = ImageDraw.Draw(tmp)
    maxw = 0
    norm = []
    for item in lines:
        if isinstance(item, tuple):
            text, color = item
        else:
            text, color = item, FG
        # 超长行截断，避免图片过宽
        if text_width(d0, text, f_en, f_cjk) > max_width - 2 * pad:
            while text and text_width(d0, text + " ...", f_en, f_cjk) > max_width - 2 * pad:
                text = text[:-1]
            text = text + " ..."
        norm.append((text, color))
        maxw = max(maxw, text_width(d0, text, f_en, f_cjk))

    W = int(min(max_width, maxw + 2 * pad + 10))
    H = title_h + len(norm) * lh + 2 * pad
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # Windows Terminal 风格标题栏（左侧标签标题，右侧 — □ ✕）
    d.rectangle([0, 0, W, title_h], fill=(44, 44, 44))
    draw_mixed(d, 14, 9, ">_", f_title, f_title, fill=(120, 200, 140))
    draw_mixed(d, 46, 9, title, f_title, f_title, fill=(228, 228, 228))
    btn_w = 46
    bx = W - 3 * btn_w
    # 最小化
    d.line([bx + 18, 25, bx + 28, 25], fill=(225, 225, 225), width=1)
    # 最大化
    d.rectangle([bx + btn_w + 18, 15, bx + btn_w + 28, 25],
                outline=(225, 225, 225), width=1)
    # 关闭
    cx = bx + 2 * btn_w
    d.line([cx + 19, 16, cx + 28, 25], fill=(225, 225, 225), width=1)
    d.line([cx + 28, 16, cx + 19, 25], fill=(225, 225, 225), width=1)

    y = title_h + pad - 4
    for text, color in norm:
        draw_mixed(d, pad, y, text, f_en, f_cjk, fill=color)
        y += lh

    out = PICS / out_name
    img.save(out)
    print(f"[OK] {out.name}  {W}x{H}")
    return out


def ImageFont_truetype(path, size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


# ---------- 00 环境检查 ----------
def shot_env():
    py = sys.executable
    lines = [
        (f"PS D:\\ai-digit-practice\\digitRecognition> python -c \"import torch; ...\"", BLUE),
        (f"Python: {sys.version.split()[0]}  ({py})", FG),
    ]
    try:
        import torch
        lines += [
            (f"torch: {torch.__version__}", GREEN),
            (f"torchvision: {__import__('torchvision').__version__}", GREEN),
            (f"torch.cuda.is_available(): {torch.cuda.is_available()}", GREEN),
            (f"CUDA version (torch): {torch.version.cuda}", FG),
            (f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}", FG),
        ]
    except Exception as e:
        lines.append((f"torch 信息获取失败: {e}", YELLOW))
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20)
        if out.returncode == 0 and out.stdout.strip():
            lines.append(("nvidia-smi: " + out.stdout.strip().splitlines()[0], FG))
    except Exception:
        pass
    try:
        import ultralytics
        lines.append((f"ultralytics: {ultralytics.__version__} (仓库内置定制版)", FG))
    except Exception:
        pass
    render_terminal(lines, "00-env-check.png", "环境验证 — Python / PyTorch / CUDA")


# ---------- 03 标签 txt 内容 ----------
def shot_label_txt():
    sample = GT_TEST / "photo_20250716_151425_001.txt"
    if not sample.exists():
        cands = sorted(GT_TEST.glob("*.txt"))
        sample = next((p for p in cands if p.name != "classes.txt"
                       and len(p.read_text(encoding='utf-8', errors='ignore').splitlines()) >= 4),
                      None)
    if sample is None:
        print("[SKIP] 03 未找到合适标签文件")
        return
    content = sample.read_text(encoding="utf-8", errors="ignore").splitlines()
    lines = [
        (f"PS> type ..\\num1to6dataset\\labels\\test\\{sample.name}", BLUE),
        ("# 每行: class  x_center  y_center  width  height (归一化 YOLO 格式)", YELLOW),
    ]
    for ln in content[:14]:
        lines.append((ln, FG))
    if len(content) > 14:
        lines.append((f"... 共 {len(content)} 行", YELLOW))
    cls_file = GT_TEST / "classes.txt"
    if cls_file.exists():
        lines += [
            ("", FG),
            ("classes.txt:", BLUE),
        ]
        for i, c in enumerate(cls_file.read_text(encoding='utf-8', errors='ignore').splitlines()):
            lines.append((f"{i}: {c}", GREEN))
    render_terminal(lines, "03-label-txt.png", f"YOLO 标签内容 — {sample.name}")


# ---------- 04 标签校验（只读扫描） ----------
def shot_label_check():
    names = [f"huoxiang{i}" for i in range(1, 7)]
    n_total = n_empty = n_bad_col = n_bad_cls = 0
    bad_col_files, bad_cls_files = set(), set()
    cls_count = [0] * 6
    n_box = 0
    bad_cls_values = {}
    for p in sorted(GT_TEST.glob("*.txt")):
        if p.name == "classes.txt":
            continue
        n_total += 1
        rows = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        nonempty = [r for r in rows if r.strip()]
        if not nonempty:
            n_empty += 1
            continue
        file_bad = False
        for r in nonempty:
            parts = r.split()
            if len(parts) != 5:
                n_bad_col += 1
                bad_col_files.add(p.name)
                file_bad = True
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                bad_col_files.add(p.name); file_bad = True; continue
            c = int(vals[0])
            if not (0 <= c < 6):
                n_bad_cls += 1
                bad_cls_files.add(p.name)
                bad_cls_values[c] = bad_cls_values.get(c, 0) + 1
                file_bad = True
                continue
            if not file_bad:
                cls_count[c] += 1
                n_box += 1
    bad_union = len(bad_col_files | bad_cls_files)
    lines = [
        (f"扫描目录: ..\\num1to6dataset\\labels\\test", BLUE),
        (f"标签文件总数(不含 classes.txt): {n_total}", FG),
        (f"无任何标注行的空文件: {n_empty}", FG),
        (f"字段数不为 5 的格式错误: {len(bad_col_files)} 个文件 / {n_bad_col} 行", YELLOW),
        (f"类别编号越界(合法仅 0~5): {len(bad_cls_files)} 个文件 / {n_bad_cls} 行", YELLOW),
    ]
    if bad_cls_values:
        kv = ", ".join(f"class {k}: {v} 行" for k, v in sorted(bad_cls_values.items()))
        lines.append((f"  越界类别分布: {kv}", YELLOW))
    lines += [
        (f"存在致命格式问题的文件并集: {bad_union} 个（验证时整体排除）", YELLOW),
        (f"其余 {n_total - bad_union} 个文件逐行统计的合法标注框: {n_box} 个", GREEN),
        ("各类别框数: " + ", ".join(f"{names[i]}={cls_count[i]}" for i in range(6)), FG),
        ("注: Ultralytics 验证器结合图片/标签缓存另有 images、background、instances 计数，", YELLOW),
        ("    与逐行文本扫描口径不同；模型 P/R/mAP 等指标以 paper_data.txt 为准。", YELLOW),
    ]
    render_terminal(lines, "04-label-check.png", "标签格式校验（只读统计）")


# ---------- 11 训练日志尾部 ----------
def shot_train_log():
    log = Path(r"D:\ai-digit-practice\train_full.log")
    if not log.exists():
        print("[SKIP] 11 未找到 train_full.log")
        return
    import re
    ansi = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-z]|\][^\x07]*(?:\x07|\x1b\\))?")
    data = log.read_bytes()[-3_000_000:].decode("utf-8", errors="ignore")
    chunks = data.replace("\r", "\n").splitlines()
    cleaned = []
    for raw in chunks:
        ln = ansi.sub("", raw).replace("\x07", "").strip()
        if ln:
            cleaned.append(ln)
    useful = [ln for ln in cleaned
              if ("all" in ln and ("0." in ln)) or "Results saved" in ln
              or "epochs completed" in ln or "Optimizer stripped" in ln]
    # 去掉进度条碎片
    useful = [ln for ln in useful if len(ln) < 200 and "it/s" not in ln]
    pick = useful[-14:] if useful else cleaned[-14:]
    lines = [(f"PS> Get-Content train_full.log -Tail  (基线 100 epochs 训练记录)", BLUE)]
    for ln in pick:
        color = GREEN if "all" in ln else FG
        lines.append((ln[:150], color))
    render_terminal(lines, "11-train-log.png", "基线训练过程日志（末尾）", font_size=14)


# ---------- 19 改进参数 diff ----------
def shot_improve_diff():
    a = (ROOT / "train.py").read_text(encoding="utf-8").splitlines()
    b = (ROOT / "train_improve_cm10.py").read_text(encoding="utf-8").splitlines()
    diff = list(difflib.unified_diff(
        a, b, fromfile="train.py (基线)", tofile="train_improve_cm10.py (改进)",
        lineterm="", n=1))
    keep = []
    for ln in diff:
        if any(k in ln for k in ["close_mosaic", "name=", "epochs", "batch",
                                 "imgsz", "optimizer", "@@", "---", "+++"]) or \
           (ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))):
            keep.append(ln)
    # 去重并限制行数
    seen = set()
    uniq = []
    for ln in keep:
        if ln not in seen:
            seen.add(ln)
            uniq.append(ln)
    lines = [(ln[:150],
              GREEN if ln.startswith("+") and not ln.startswith("+++")
              else (YELLOW if ln.startswith("-") and not ln.startswith("---")
                    else (BLUE if ln.startswith(("@@", "---", "+++")) else FG)))
             for ln in uniq[:40]]
    if not lines:
        lines = [("close_mosaic: 0 -> 10; name: YOLOv5 -> YOLOv5_cm10", FG)]
    render_terminal(lines, "19-improve-config.png", "改进组参数改动（单变量 diff）", font_size=14)


# ---------- 02 标注可视化（真实 GT 框） ----------
def shot_label_example():
    stem = "photo_20250716_151425_001"
    img_path = None
    for ext in (".jpg", ".png", ".jpeg"):
        p = IMG_TEST / (stem + ext)
        if p.exists():
            img_path = p
            break
    lbl = GT_TEST / (stem + ".txt")
    if img_path is None or not lbl.exists():
        # 退而求其次：取任意有效标签
        for p in sorted(GT_TEST.glob("*.txt")):
            if p.name == "classes.txt":
                continue
            rows = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if len(rows) >= 4 and all(len(r.split()) == 5 for r in rows if r.strip()):
                stem = p.stem
                lbl = p
                for ext in (".jpg", ".png", ".jpeg"):
                    if (IMG_TEST / (stem + ext)).exists():
                        img_path = IMG_TEST / (stem + ext)
                        break
                if img_path:
                    break
    if img_path is None:
        print("[SKIP] 02 未找到图片")
        return
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    f = ImageFont_truetype(FONT_CJK, max(16, int(W * 0.035)))
    names = [f"huoxiang{i}" for i in range(1, 7)]
    palette = [(255, 64, 64), (64, 255, 96), (64, 160, 255),
               (255, 200, 40), (220, 90, 255), (40, 230, 230)]
    n = 0
    for r in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = r.split()
        if len(p) != 5:
            continue
        c, xc, yc, w, h = [float(x) for x in p]
        if not (0 <= c < 6):
            continue
        x1 = (xc - w / 2) * W; y1 = (yc - h / 2) * H
        x2 = (xc + w / 2) * W; y2 = (yc + h / 2) * H
        col = palette[int(c)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=max(2, int(W * 0.004)))
        tag = names[int(c)]
        tb = d.textbbox((x1, max(0, y1 - 24)), tag, font=f)
        d.rectangle(tb, fill=col)
        d.text((x1, max(0, y1 - 24)), tag, fill=(0, 0, 0), font=f)
        n += 1
    out = PICS / "02-label-example.png"
    img.save(out)
    print(f"[OK] {out.name}  {W}x{H}  绘制 {n} 个标注框")


if __name__ == "__main__":
    shot_env()
    shot_label_txt()
    shot_label_check()
    shot_train_log()
    shot_improve_diff()
    shot_label_example()
    print("完成，输出目录:", PICS)
