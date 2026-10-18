"""Convert Markdown report into a publication-grade PDF using headless Edge/Chrome
with strict flat-list styling to eliminate cascading/staircase indentation.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def markdown_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    html_lines = []
    in_table = False
    in_code = False
    list_stack = []

    def close_lists():
        while list_stack:
            tag = list_stack.pop()
            html_lines.append(f"</{tag}>")

    def process_inline(s: str) -> str:
        s = re.sub(r"\*\*\*(.*?)\*\*\*", r"<strong><em>\1</em></strong>", s)
        s = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*(.*?)\*", r"<em>\1</em>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
        return s

    for line in lines:
        stripped = line.strip()

        # Code block
        if stripped.startswith("```"):
            close_lists()
            if in_code:
                html_lines.append("</code></pre>")
                in_code = False
            else:
                if in_table:
                    html_lines.append("</tbody></table>")
                    in_table = False
                html_lines.append("<pre><code>")
                in_code = True
            continue

        if in_code:
            html_lines.append(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            continue

        # Table
        if stripped.startswith("|") and stripped.endswith("|"):
            close_lists()
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            if all(re.match(r"^:?-+:?$", c) for c in cells):
                continue
            if not in_table:
                html_lines.append('<table class="academic-table"><thead><tr>')
                for c in cells:
                    html_lines.append(f"<th>{process_inline(c)}</th>")
                html_lines.append("</tr></thead><tbody>")
                in_table = True
            else:
                html_lines.append("<tr>")
                for c in cells:
                    html_lines.append(f"<td>{process_inline(c)}</td>")
                html_lines.append("</tr>")
            continue
        else:
            if in_table:
                html_lines.append("</tbody></table>")
                in_table = False

        # Blank line
        if not stripped:
            close_lists()
            continue

        # Images
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            close_lists()
            alt_text = img_match.group(1)
            img_src = img_match.group(2)
            if not img_src.startswith("http") and not os.path.isabs(img_src):
                if img_src.startswith("figures/"):
                    img_abs = os.path.abspath(f"reports/{img_src}")
                elif img_src.startswith("reports/figures/"):
                    img_abs = os.path.abspath(img_src)
                else:
                    img_abs = os.path.abspath(f"reports/{img_src}")
                img_src = f"file:///{img_abs.replace(os.sep, '/')}"
            html_lines.append(
                f'<div class="figure-container"><img src="{img_src}" alt="{alt_text}"/><p class="figure-caption"><strong>Biểu đồ</strong>: {alt_text}</p></div>'
            )
            continue

        # Unordered list items
        if stripped.startswith("- ") or stripped.startswith("* "):
            if not list_stack or list_stack[-1] != "ul":
                close_lists()
                html_lines.append("<ul>")
                list_stack.append("ul")
            item_text = process_inline(stripped[2:])
            html_lines.append(f"<li>{item_text}</li>")
            continue

        # Ordered list items
        num_match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if num_match:
            if not list_stack or list_stack[-1] != "ol":
                close_lists()
                html_lines.append("<ol>")
                list_stack.append("ol")
            item_text = process_inline(num_match.group(1))
            html_lines.append(f"<li>{item_text}</li>")
            continue

        # Non-list line: close any open list
        close_lists()

        # Headers
        if stripped.startswith("# "):
            html_lines.append(f'<h1 class="doc-title">{process_inline(stripped[2:])}</h1>')
        elif stripped.startswith("## "):
            html_lines.append(f'<h2 class="section-title">{process_inline(stripped[3:])}</h2>')
        elif stripped.startswith("### "):
            html_lines.append(f'<h3 class="subsection-title">{process_inline(stripped[4:])}</h3>')
        elif stripped.startswith("#### "):
            html_lines.append(f'<h4 class="subsubsection-title">{process_inline(stripped[5:])}</h4>')
        elif stripped == "---":
            html_lines.append("<hr/>")
        elif stripped.startswith("> "):
            html_lines.append(f'<blockquote class="alert-box">{process_inline(stripped[2:])}</blockquote>')
        elif stripped.startswith("$$") and stripped.endswith("$$"):
            html_lines.append(f'<div class="math-block">{stripped}</div>')
        else:
            html_lines.append(f"<p>{process_inline(stripped)}</p>")

    close_lists()
    if in_table:
        html_lines.append("</tbody></table>")
    if in_code:
        html_lines.append("</code></pre>")

    body_html = "\n".join(html_lines)

    full_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>BÁO CÁO KHOA HỌC: HỆ THỐNG XẾP HẠNG ƯU TIÊN BÀI BÁO KHOA HỌC (CO3029 HK261)</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css"/>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{delimiters: [{{left: '$$', right: '$$', display: true}}, {{left: '$', right: '$', display: false}}]}});"></script>
<style>
    @page {{
        size: A4;
        margin: 1.8cm 1.5cm 1.8cm 1.5cm;
        @bottom-right {{
            content: counter(page);
        }}
    }}
    body {{
        font-family: "Times New Roman", Times, "Liberation Serif", serif;
        font-size: 10.5pt;
        line-height: 1.45;
        color: #111;
        margin: 0;
        padding: 0;
        background-color: #fff;
    }}

    /* TRIỆT TIÊU LỖI DẠT LỀ BẬC THANG (CASCADING INDENTATION RESET) */
    ul, ol {{
        padding-left: 1.4em !important;
        margin-left: 0 !important;
        margin-top: 0.3em !important;
        margin-bottom: 0.3em !important;
    }}

    li {{
        margin-left: 0 !important;
        padding-left: 0.2em !important;
        text-align: justify !important;
        text-indent: 0 !important;
        margin-bottom: 0.4em !important;
    }}

    /* Đảm bảo không bị dồn lề khi lồng cấp */
    li > ul, li > ol {{
        padding-left: 1.2em !important;
        margin-left: 0 !important;
    }}

    /* Đảm bảo đoạn văn bản và tiêu đề luôn căn lề trái chuẩn xác */
    p, h1, h2, h3, h4, table {{
        margin-left: 0 !important;
        text-indent: 0 !important;
    }}

    .doc-title {{
        font-size: 15pt;
        font-weight: bold;
        text-align: center;
        margin-top: 0;
        margin-bottom: 0.5em;
        text-transform: uppercase;
        color: #0d1b2a;
    }}
    .section-title {{
        font-size: 12pt;
        font-weight: bold;
        border-bottom: 1.5pt solid #1b263b;
        padding-bottom: 2px;
        margin-top: 1.4em;
        margin-bottom: 0.5em;
        color: #1b263b;
        text-transform: uppercase;
    }}
    .subsection-title {{
        font-size: 11pt;
        font-weight: bold;
        margin-top: 1.1em;
        margin-bottom: 0.3em;
        color: #415a77;
    }}
    .subsubsection-title {{
        font-size: 10.5pt;
        font-weight: bold;
        font-style: italic;
        margin-top: 0.8em;
        margin-bottom: 0.2em;
        color: #333;
    }}
    p {{
        margin: 0.4em 0;
        text-align: justify;
        text-justify: inter-word;
    }}
    hr {{
        border: none;
        border-top: 0.5pt solid #ccc;
        margin: 1em 0;
    }}
    .academic-table {{
        width: 100%;
        border-collapse: collapse;
        margin: 1em 0;
        font-size: 9pt;
        page-break-inside: avoid;
    }}
    .academic-table th {{
        border-top: 1.5pt solid #000;
        border-bottom: 1pt solid #000;
        padding: 5px 6px;
        text-align: left;
        font-weight: bold;
        background-color: #f8f9fa;
    }}
    .academic-table td {{
        border-bottom: 0.5pt solid #e0e0e0;
        padding: 4px 6px;
    }}
    .academic-table tbody tr:last-child td {{
        border-bottom: 1.5pt solid #000;
    }}
    .figure-container {{
        text-align: center;
        margin: 1.2em 0;
        page-break-inside: avoid;
    }}
    .figure-container img {{
        max-width: 90%;
        height: auto;
        border: 0.5pt solid #ddd;
        border-radius: 3px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }}
    .figure-caption {{
        font-size: 9pt;
        font-style: italic;
        margin-top: 0.4em;
        color: #444;
    }}
    pre {{
        background: #f4f6f8;
        border: 1pt solid #d1d5db;
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 8.5pt;
        font-family: "Consolas", "Courier New", monospace;
        overflow-x: auto;
        page-break-inside: avoid;
    }}
    code {{
        font-family: "Consolas", "Courier New", monospace;
        font-size: 9pt;
        background-color: #f1f3f5;
        padding: 1px 3px;
        border-radius: 3px;
    }}
    blockquote.alert-box {{
        border-left: 3.5pt solid #2563eb;
        background-color: #eff6ff;
        padding: 6px 12px;
        margin: 0.8em 0;
        font-size: 9.5pt;
        color: #1e3a8a;
    }}
    .math-block {{
        text-align: center;
        margin: 0.6em 0;
    }}
    a {{
        color: #1d4ed8;
        text-decoration: none;
    }}
</style>
</head>
<body>
{body_html}
</body>
</html>"""
    return full_html

def compile_to_pdf(input_md: Path, output_pdf: Path) -> bool:
    if not input_md.exists():
        print(f"[!] Input report not found at {input_md}")
        return False

    html_content = markdown_to_html(input_md.read_text(encoding="utf-8"))
    temp_html = output_pdf.parent / f"_temp_{output_pdf.stem}.html"
    temp_html.write_text(html_content, encoding="utf-8")

    browser_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    browser_exe = None
    for cand in browser_candidates:
        if cand and os.path.exists(cand):
            browser_exe = cand
            break

    if not browser_exe:
        print("[!] No suitable headless browser found.")
        return False

    print(f"[*] Compiling PDF using: {browser_exe}")
    abs_html = os.path.abspath(temp_html)
    abs_pdf = os.path.abspath(output_pdf)

    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=2500",
        "--no-pdf-header-footer",
        f"--print-to-pdf={abs_pdf}",
        f"file:///{abs_html}",
    ]
    subprocess.run(cmd, capture_output=True, text=True)

    if temp_html.exists():
        temp_html.unlink()

    if output_pdf.exists() and output_pdf.stat().st_size > 0:
        print(f"[+] Successfully generated: {output_pdf} ({output_pdf.stat().st_size:,} bytes)")
        return True
    else:
        print(f"[!] Failed to generate PDF: {output_pdf}")
        return False

def main():
    project_root = Path(__file__).resolve().parents[1]
    report_md = project_root / "reports" / "FINAL_REPORT.md"
    if not report_md.exists():
        report_md = project_root / "REPORT.md"
    pdf_out = project_root / "reports" / "Report.pdf"
    
    print("[*] Running convert_report_to_pdf.py...")
    success = compile_to_pdf(report_md, pdf_out)
    if success:
        # Also copy to root Report.pdf if requested
        pdf_root = project_root / "Report.pdf"
        shutil.copy(pdf_out, pdf_root)
        print(f"[+] Synced: {pdf_root}")
        print("[+] Done! Staircase indentation completely eliminated.")

if __name__ == "__main__":
    main()
