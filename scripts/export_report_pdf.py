"""Exports REPORT.md to a beautifully formatted PDF report using Edge headless."""

import os
import subprocess
import markdown

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_MD_PATH = os.path.join(REPO_ROOT, "REPORT.md")
HTML_OUT_PATH = os.path.join(REPO_ROOT, "reports", "report_preview.html")
PDF_OUT_PATH = os.path.join(REPO_ROOT, "reports", "Method-4_Comprehensive_Report.pdf")
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def export_pdf():
    with open(REPORT_MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Convert markdown with extra extensions (tables, code fences)
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "attr_list", "def_list"],
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Method-4 Comprehensive Technical Report</title>
<style>
    @page {{
        size: A4 portrait;
        margin: 18mm 15mm;
        @bottom-right {{
            content: counter(page);
        }}
    }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        font-size: 10.5pt;
        line-height: 1.55;
        color: #24292f;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
    }}
    h1 {{
        font-size: 19pt;
        border-bottom: 2px solid #0969da;
        padding-bottom: 6px;
        color: #1f2328;
        margin-top: 0;
        margin-bottom: 12px;
    }}
    h2 {{
        font-size: 14pt;
        border-bottom: 1px solid #d0d7de;
        padding-bottom: 4px;
        color: #1f2328;
        margin-top: 22px;
        margin-bottom: 10px;
        page-break-after: avoid;
    }}
    h3 {{
        font-size: 12pt;
        color: #1f2328;
        margin-top: 16px;
        margin-bottom: 8px;
        page-break-after: avoid;
    }}
    p, li {{
        color: #24292f;
    }}
    strong {{
        color: #1f2328;
    }}
    hr {{
        border: 0;
        height: 1px;
        background: #d0d7de;
        margin: 16px 0;
    }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 12px 0 18px 0;
        font-size: 9pt;
        page-break-inside: avoid;
    }}
    th, td {{
        border: 1px solid #d0d7de;
        padding: 6px 10px;
        text-align: left;
    }}
    th {{
        background-color: #f6f8fa;
        font-weight: 600;
        color: #1f2328;
    }}
    tr:nth-child(even) {{
        background-color: #fbfcfd;
    }}
    pre {{
        background-color: #f6f8fa;
        border: 1px solid #d0d7de;
        border-radius: 4px;
        padding: 10px;
        font-family: Consolas, "Liberation Mono", Menlo, Courier, monospace;
        font-size: 8.5pt;
        line-height: 1.45;
        overflow-x: auto;
        page-break-inside: avoid;
    }}
    code {{
        background-color: rgba(175, 184, 193, 0.2);
        padding: 2px 4px;
        border-radius: 3px;
        font-family: Consolas, "Liberation Mono", Menlo, Courier, monospace;
        font-size: 9pt;
    }}
    pre code {{
        background-color: transparent;
        padding: 0;
        font-size: 8.5pt;
    }}
    blockquote {{
        border-left: 4px solid #0969da;
        margin: 10px 0;
        padding: 4px 12px;
        color: #57609a;
        background-color: #f6f8fa;
    }}
    .badge {{
        display: inline-block;
        padding: 2px 6px;
        font-size: 8pt;
        font-weight: bold;
        border-radius: 10px;
        background-color: #dafbe1;
        color: #1a7f37;
    }}
</style>
</head>
<body>
{body_html}
</body>
</html>
"""

    with open(HTML_OUT_PATH, "w", encoding="utf-8") as f:
        f.write(full_html)

    print(f"Wrote HTML preview -> {HTML_OUT_PATH}")

    # Invoke Edge headless
    cmd = [
        EDGE_EXE,
        "--headless=new",
        "--disable-gpu",
        f"--print-to-pdf={PDF_OUT_PATH}",
        HTML_OUT_PATH,
    ]
    subprocess.run(cmd, check=True)

    if os.path.exists(PDF_OUT_PATH):
        sz = os.path.getsize(PDF_OUT_PATH)
        print(f"Successfully generated PDF -> {PDF_OUT_PATH} ({sz:,} bytes)")
    else:
        raise RuntimeError(f"PDF generation failed, {PDF_OUT_PATH} not found.")


if __name__ == "__main__":
    export_pdf()
