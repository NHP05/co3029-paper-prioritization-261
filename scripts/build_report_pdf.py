"""Build a print-quality offline A4 PDF report from reports/REPORT.md via Pandoc + Headless Chrome."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pypdf import PdfReader

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_PRINT_CSS = """
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
}

* {
  box-sizing: border-box;
}

html, body {
  font-family: "Segoe UI", "Arial", "DejaVu Sans", sans-serif;
  font-size: 10.2pt;
  line-height: 1.52;
  color: #1a202c;
  background: #ffffff;
  margin: 0;
  padding: 0;
}

header#title-block-header {
  border-bottom: 2.5px solid #1b365d;
  padding-bottom: 10px;
  margin-bottom: 18px;
}

h1.title {
  font-size: 20pt;
  color: #1b365d;
  margin: 0 0 6px 0;
  line-height: 1.25;
}

p.subtitle {
  font-size: 11.5pt;
  color: #2c5282;
  margin: 0 0 4px 0;
  font-weight: 600;
}

h1, h2, h3, h4 {
  color: #1b365d;
  page-break-after: avoid;
  break-after: avoid;
  margin-top: 16px;
  margin-bottom: 7px;
}

h1 {
  font-size: 15.5pt;
  border-bottom: 1.5px solid #cbd5e0;
  padding-bottom: 3px;
}

h2 {
  font-size: 12.5pt;
  color: #2c5282;
}

h3 {
  font-size: 10.8pt;
  color: #2d3748;
}

p {
  margin: 0 0 8px 0;
  text-align: justify;
}

ul, ol {
  margin: 4px 0 9px 0;
  padding-left: 20px;
}

li {
  margin-bottom: 3px;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 14px 0;
  font-size: 8.8pt;
  page-break-inside: auto;
}

thead {
  display: table-header-group;
}

tr {
  page-break-inside: avoid;
  break-inside: avoid;
}

th {
  background-color: #1b365d;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 6px 7px;
  border: 1px solid #1b365d;
}

td {
  padding: 5px 7px;
  border: 1px solid #cbd5e0;
  vertical-align: top;
}

tbody tr:nth-child(even) td {
  background-color: #f7fafc;
}

blockquote {
  margin: 10px 0;
  padding: 8px 12px;
  border-left: 4px solid #2c5282;
  background-color: #edf2f7;
  color: #2d3748;
  page-break-inside: avoid;
  break-inside: avoid;
}

code {
  font-family: "Consolas", "DejaVu Sans Mono", monospace;
  font-size: 8.8pt;
  background-color: #edf2f7;
  padding: 1px 4px;
  border-radius: 3px;
}

pre {
  background-color: #f7fafc;
  border: 1px solid #cbd5e0;
  border-radius: 4px;
  padding: 8px 10px;
  overflow-x: auto;
  font-size: 8.4pt;
  line-height: 1.4;
  page-break-inside: avoid;
  break-inside: avoid;
}

pre code {
  background: none;
  padding: 0;
}

figure {
  margin: 12px 0 14px 0;
  text-align: center;
  page-break-inside: avoid;
  break-inside: avoid;
}

img {
  max-width: 100%;
  height: auto;
  border: 1px solid #e2e8f0;
  border-radius: 3px;
}

figcaption {
  font-size: 8.8pt;
  color: #4a5568;
  font-style: italic;
  margin-top: 5px;
}

math {
  font-size: 10pt;
}

nav#TOC {
  background: #f7fafc;
  border: 1px solid #cbd5e0;
  padding: 10px 14px;
  margin-bottom: 16px;
  border-radius: 4px;
}

nav#TOC ul {
  margin: 4px 0;
}
"""


def _find_pandoc() -> Path:
    """Locate Pandoc executable via PATH or standard user/system install directories."""
    which_pandoc = shutil.which("pandoc")
    if which_pandoc:
        return Path(which_pandoc)

    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(Path(local_app) / "Pandoc" / "pandoc.exe")
    candidates.append(Path.home() / "AppData" / "Local" / "Pandoc" / "pandoc.exe")
    prog_files = os.environ.get("PROGRAMFILES", "")
    if prog_files:
        candidates.append(Path(prog_files) / "Pandoc" / "pandoc.exe")

    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate pandoc executable on PATH or standard install dirs.")


def _find_browser() -> Path:
    """Locate headless-capable Chromium/Chrome/Edge browser executable."""
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return Path(found)

    candidates: list[Path] = []
    for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(env_var, "")
        if not base:
            continue
        b = Path(base)
        candidates.extend(
            [
                b / "Google" / "Chrome" / "Application" / "chrome.exe",
                b / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            ]
        )

    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate Chrome or Edge executable for headless PDF print.")


def verify_pdf(pdf_path: Path) -> dict[str, Any]:
    """Read generated PDF via pypdf to verify page count and non-empty text extraction."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Generated PDF does not exist: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    num_pages = len(reader.pages)
    if num_pages < 1:
        raise RuntimeError(f"PDF has 0 pages: {pdf_path}")
    total_chars = sum(len((p.extract_text() or "").strip()) for p in reader.pages)
    if total_chars < 50:
        raise RuntimeError(f"PDF text extraction suspiciously small ({total_chars} chars): {pdf_path}")
    return {
        "pdf_path": str(pdf_path),
        "num_pages": int(num_pages),
        "total_chars": int(total_chars),
        "size_bytes": int(pdf_path.stat().st_size),
    }


def build_report_pdf(
    md_path: Path | None = None,
    pdf_path: Path | None = None,
    toc: bool = True,
) -> dict[str, Any]:
    """Compile Markdown report to standalone HTML with Pandoc and print to A4 PDF via Chrome."""
    md_file = (md_path or (_PROJECT_ROOT / "reports" / "REPORT.md")).resolve()
    out_pdf = (pdf_path or (_PROJECT_ROOT / "reports" / "REPORT.pdf")).resolve()
    if not md_file.exists():
        raise FileNotFoundError(f"Markdown report not found: {md_file}")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    pandoc_exe = _find_pandoc()
    browser_exe = _find_browser()

    with tempfile.TemporaryDirectory(prefix="report_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        css_file = tmp_path / "print_style.css"
        css_file.write_text(_PRINT_CSS, encoding="utf-8")
        html_file = tmp_path / "report.html"

        resource_paths = os.pathsep.join(
            [
                str(md_file.parent),
                str(_PROJECT_ROOT),
                str(_PROJECT_ROOT / "reports"),
            ]
        )
        pandoc_cmd = [
            str(pandoc_exe),
            str(md_file),
            "--from=markdown+tex_math_dollars+pipe_tables+fenced_code_blocks+footnotes+table_captions",
            "--to=html5",
            "--standalone",
            "--mathml",
            "--embed-resources",
            f"--resource-path={resource_paths}",
            f"--css={css_file}",
            "-o",
            str(html_file),
        ]
        if toc:
            pandoc_cmd.extend(["--toc", "--toc-depth=3"])

        subprocess.run(pandoc_cmd, check=True, capture_output=True, text=True, encoding="utf-8")

        chrome_cmd = [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_file.as_uri(),
        ]
        subprocess.run(chrome_cmd, check=True, capture_output=True, text=True, encoding="utf-8")

    return verify_pdf(out_pdf)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build reports/REPORT.pdf from reports/REPORT.md.")
    parser.add_argument("--md", type=str, default=None, help="Input Markdown path.")
    parser.add_argument("--pdf", type=str, default=None, help="Output PDF path.")
    parser.add_argument("--no-toc", action="store_true", help="Disable Table of Contents.")
    args = parser.parse_args(argv)

    info = build_report_pdf(
        md_path=Path(args.md) if args.md else None,
        pdf_path=Path(args.pdf) if args.pdf else None,
        toc=not args.no_toc,
    )
    print(
        f"Built PDF: {info['pdf_path']} | pages={info['num_pages']} | "
        f"chars={info['total_chars']:,} | size={info['size_bytes'] / 1024.0:.1f} KB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
