# -*- coding: utf-8 -*-
"""把 report.md 转换为 A4 中文排版 HTML，再由 Edge headless 打印为 PDF。
公式做最小离线 LaTeX->HTML 处理；图片使用相对路径，需与 report-pics 同级。
用法:
    python build_report_pdf.py [输出pdf路径] [--final]
默认在顶部加“进度预览版”提示条；--final 关闭。
"""
import html
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
MD = ROOT / "report.md"
HTML_OUT = ROOT / "report_preview.html"

FINAL = "--final" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
PDF_OUT = Path(args[0]) if args else ROOT / "report_preview.pdf"
if not PDF_OUT.is_absolute():
    PDF_OUT = ROOT / PDF_OUT


# ---------- 最小 LaTeX -> HTML（仅覆盖本报告用到的写法） ----------
def _brace_group(s, i):
    """s[i] == '{'，返回 (组内文本, 右括号下标)。"""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j
    return s[i + 1:], len(s) - 1


def _scripts(s, mark, tag):
    out, i = [], 0
    while i < len(s):
        if s[i] == mark and i + 1 < len(s):
            if s[i + 1] == "{":
                grp, j = _brace_group(s, i + 1)
                out.append(f"<{tag}>{_scripts(grp, '_', 'sub') if False else grp}</{tag}>")
                i = j + 1
            else:
                out.append(f"<{tag}>{s[i + 1]}</{tag}>")
                i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def tex_to_html(tex: str) -> str:
    s = tex.strip()
    # \frac{a}{b}
    while "\\frac" in s:
        k = s.index("\\frac")
        i = k + 5
        while s[i] != "{":
            i += 1
        a, j1 = _brace_group(s, i)
        i = j1 + 1
        while s[i] != "{":
            i += 1
        b, j2 = _brace_group(s, i)
        s = s[:k] + f"({tex_to_html(a)})/({tex_to_html(b)})" + s[j2 + 1:]
    # \sqrt{x}
    while "\\sqrt" in s:
        k = s.index("\\sqrt")
        i = k + 5
        if i < len(s) and s[i] == "{":
            a, j = _brace_group(s, i)
            repl, end = "√(" + tex_to_html(a) + ")", j + 1
        else:
            a = s[i] if i < len(s) else ""
            repl, end = "√" + a, i + 1
        s = s[:k] + repl + s[end:]
    # \hat{x}
    s = re.sub(r"\\hat\s*\{([^}]*)\}", lambda m: m.group(1) + "&#770;", s)
    s = re.sub(r"\\hat\s*([A-Za-z0-9])", r"\1&#770;", s)
    symbols = {
        r"\qquad": "&emsp;&emsp;", r"\quad": "&emsp;",
        r"\left|": "|", r"\right|": "|",
        r"\cdot": "·", r"\approx": "≈", r"\ge": "≥", r"\le": "≤",
        r"\times": "×", r"\cdots": "⋯", r"\ldots": "…",
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\mu": "μ",
        r"\sigma": "σ", r"\Delta": "Δ", r"\infty": "∞",
    }
    for k, v in symbols.items():
        s = s.replace(k, v)
    s = _scripts(s, "^", "sup")
    s = _scripts(s, "_", "sub")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)   # 其余未知命令去掉反斜杠
    s = s.replace("{", "").replace("}", "")
    return s


def extract_math(text: str):
    store = []

    def repl_display(m):
        h = tex_to_html(m.group(1))
        store.append(f'<div class="math-display">{h}</div>')
        return f"\n\n@@MATH{len(store) - 1}@@\n\n"

    def repl_inline(m):
        h = tex_to_html(m.group(1))
        store.append(f'<span class="math-inline">{h}</span>')
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\\\[(.*?)\\\]", repl_display, text, flags=re.S)
    text = re.sub(r"\\\((.*?)\\\)", repl_inline, text, flags=re.S)
    return text, store


def restore_math(body: str, store):
    for i, h in enumerate(store):
        body = body.replace(f"<p>@@MATH{i}@@</p>", h)
        body = body.replace(f"@@MATH{i}@@", h)
    return body


CSS = """
@page { size: A4; margin: 2.0cm 2.2cm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei","微软雅黑","SimSun",sans-serif;
       font-size: 10.5pt; line-height: 1.65; color:#1a1a1a; }
h1 { font-size: 20pt; text-align:center; margin: 0 0 14pt; }
h2 { font-size: 15pt; border-bottom:2px solid #2e7d32; padding-bottom:4px;
     margin-top:20pt; color:#1b5e20; page-break-after:avoid; }
h3 { font-size: 12.5pt; margin-top:14pt; color:#2e7d32; page-break-after:avoid; }
p { margin: 6pt 0; text-align: justify; }
img { max-width: 92%; display:block; margin:8pt auto 2pt;
      border:1px solid #ddd; page-break-inside:avoid; }
table { border-collapse: collapse; width:100%; margin:8pt 0; font-size:9.3pt;
        page-break-inside:avoid; }
th,td { border:1px solid #888; padding:5px 7px; text-align:left; vertical-align:top; }
th { background:#e8f5e9; font-weight:bold; }
tr:nth-child(even) td { background:#fafafa; }
code { font-family: Consolas,"Courier New",monospace; background:#f2f2f2;
       padding:1px 4px; border-radius:3px; font-size:9pt; }
pre { background:#1e1e1e; color:#dcdcdc; padding:10px 12px; border-radius:6px;
      font-size:8.6pt; line-height:1.45; white-space:pre-wrap; word-break:break-all;
      page-break-inside:avoid; }
pre code { background:transparent; color:inherit; padding:0; }
blockquote { border-left:4px solid #f0ad4e; background:#fffaf0; margin:8pt 0;
             padding:6px 12px; color:#555; font-size:9.6pt; }
blockquote p { margin:3pt 0; }
ul,ol { margin:6pt 0 6pt 0; padding-left:24px; }
li { margin:3pt 0; }
hr { border:none; border-top:1px solid #ccc; margin:14pt 0; }
.math-display { text-align:center; margin:10pt 0; font-family:"Cambria Math","Times New Roman",serif;
                font-size:11pt; }
.math-inline { font-family:"Cambria Math","Times New Roman",serif; }
.banner { background:#fff3cd; border:1px solid #ffe08a; color:#7a5b00;
          padding:8px 12px; border-radius:6px; font-size:9.5pt; margin-bottom:14pt; }
"""


def build_html() -> Path:
    md_text = MD.read_text(encoding="utf-8")
    md_text, store = extract_math(md_text)
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
        output_format="html5",
    )
    body = restore_math(body, store)
    banner = "" if FINAL else (
        '<div class="banner"><b>进度预览版（非提交终稿）：</b>'
        "性能改进对比实验、本人标注/Git 截图（01、05–10）、部分章节仍在补充中；"
        "所有已填指标均来自本机真实训练与评估结果。</div>"
    )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>人工智能识别实践报告</title><style>{CSS}</style></head>
<body>{banner}{body}</body></html>"""
    HTML_OUT.write_text(doc, encoding="utf-8")
    print(f"[HTML] {HTML_OUT}")
    return HTML_OUT


def print_pdf(html_path: Path, pdf_path: Path):
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    edge = next((p for p in edge_candidates if Path(p).exists()), None)
    if not edge:
        raise FileNotFoundError("未找到 Microsoft Edge，无法无头打印 PDF")
    profile = Path.home() / "AppData/Local/Temp/edge_pdf_profile_ai"
    uri = html_path.resolve().as_uri()
    cmd = [
        edge, "--headless=new", "--disable-gpu", "--no-first-run",
        "--no-default-browser-check", f"--user-data-dir={profile}",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
        "--virtual-time-budget=8000", uri,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not pdf_path.exists() or pdf_path.stat().st_size < 20_000:
        print("Edge stdout:", r.stdout[-1000:])
        print("Edge stderr:", r.stderr[-1000:])
        raise RuntimeError("PDF 生成失败或文件过小")
    print(f"[PDF] {pdf_path}  {pdf_path.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    h = build_html()
    print_pdf(h, PDF_OUT)
