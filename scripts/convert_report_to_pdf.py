"""Convert reports/FINAL_REPORT.md into a high-quality reports/Final_Report.pdf using markdown-it and headless Edge."""

from __future__ import annotations

import pathlib
import subprocess
from markdown_it import MarkdownIt

def main() -> None:
    project_root = pathlib.Path(__file__).resolve().parents[1]
    report_md = project_root / "reports" / "FINAL_REPORT.md"
    html_out = project_root / "reports" / "_temp_report.html"
    pdf_out = project_root / "reports" / "Final_Report.pdf"

    if not report_md.exists():
        raise FileNotFoundError(f"Report not found at {report_md}")

    text = report_md.read_text(encoding="utf-8")
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    body = md.render(text)

    css_style = """
    @page {
        size: A4;
        margin: 18mm 16mm 18mm 16mm;
    }
    body {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 10pt;
        line-height: 1.55;
        color: #24292f;
        background-color: #fff;
    }
    h1 {
        font-size: 17pt;
        border-bottom: 2px solid #0969da;
        padding-bottom: 0.3em;
        margin-top: 0;
        color: #0969da;
    }
    h2 {
        font-size: 13.5pt;
        border-bottom: 1px solid #d0d7de;
        padding-bottom: 0.25em;
        margin-top: 1.2em;
        color: #1f2328;
        page-break-after: avoid;
    }
    h3 {
        font-size: 11.5pt;
        margin-top: 1em;
        color: #24292f;
        page-break-after: avoid;
    }
    h4 {
        font-size: 10.5pt;
        margin-top: 0.8em;
        page-break-after: avoid;
    }
    table {
        border-collapse: collapse;
        width: 100%;
        margin: 1em 0;
        font-size: 9pt;
        page-break-inside: avoid;
    }
    th, td {
        border: 1px solid #d0d7de;
        padding: 5px 8px;
        text-align: left;
    }
    th {
        background-color: #f6f8fa;
        font-weight: 600;
    }
    tr:nth-child(even) {
        background-color: #fcfcfc;
    }
    code {
        font-family: SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace;
        font-size: 8.5pt;
        background-color: #eff1f3;
        padding: 0.15em 0.35em;
        border-radius: 4px;
    }
    pre {
        background-color: #f6f8fa;
        border: 1px solid #d0d7de;
        border-radius: 6px;
        padding: 8px 12px;
        overflow-x: auto;
        font-size: 8pt;
        line-height: 1.35;
        page-break-inside: avoid;
    }
    pre code {
        background: none;
        padding: 0;
    }
    blockquote {
        border-left: 4px solid #0969da;
        padding: 4px 12px;
        color: #57606a;
        background-color: #f6f8fa;
        margin: 1em 0;
    }
    img {
        max-width: 90%;
        display: block;
        margin: 1em auto;
        page-break-inside: avoid;
    }
    """

    html_template = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Final Report - CO3029</title>
<style>{css_style}</style>
</head>
<body>
{body}
</body>
</html>"""

    html_out.write_text(html_template, encoding="utf-8")

    edge_candidates = [
        pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        pathlib.Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge_path = next((p for p in edge_candidates if p.exists()), None)
    if not edge_path:
        raise FileNotFoundError("Microsoft Edge executable not found for PDF export.")

    cmd = [
        str(edge_path),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_out.resolve()}",
        html_out.resolve().as_uri(),
    ]

    print(f"Converting HTML to PDF via Edge: {cmd[0]}")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        print(f"Edge process stderr: {res.stderr}")

    if pdf_out.exists():
        print(f"Successfully generated PDF: {pdf_out} ({pdf_out.stat().st_size:,} bytes)")
        if html_out.exists():
            html_out.unlink()
    else:
        raise RuntimeError("Failed to generate PDF output.")

if __name__ == "__main__":
    main()
