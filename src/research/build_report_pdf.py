"""Print reports/research/report.html to REPORT.pdf via headless Chrome.

The HTML (from build_report_page.py) carries @media print rules that shrink
type, figures, and spacing so the PDF matches the on-screen layout more
closely than a raw print of the screen stylesheet.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "research"
HTML = OUT / "report.html"
PDF = OUT / "REPORT.pdf"

CHROME_CANDIDATES = (
    # Prefer the real binary over wrappers that force a shared user-data-dir /
    # remote-debugging-port (those hang headless --print-to-pdf).
    "/opt/google/chrome/chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "google-chrome",
    "chrome",
    "msedge",
    "microsoft-edge",
)


def find_chrome() -> str:
    env = os.environ.get("CHROME_BIN") or os.environ.get("GOOGLE_CHROME_BIN")
    if env and Path(env).exists():
        return env
    for name in CHROME_CANDIDATES:
        if name.startswith("/"):
            if Path(name).exists():
                return name
            continue
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit(
        "No Chrome/Chromium found. Install one, or set CHROME_BIN to the binary."
    )


def main() -> None:
    if not HTML.exists():
        raise SystemExit(
            f"Missing {HTML}; run: python -m src.research.build_report_page"
        )

    chrome = find_chrome()
    PDF.parent.mkdir(parents=True, exist_ok=True)
    html_url = HTML.resolve().as_uri()
    timeout = int(os.environ.get("CHROME_PDF_TIMEOUT", "120"))

    # Isolated profile avoids hanging on a shared/locked Chrome user-data-dir
    # (common when a desktop Chrome or wrapper already owns the default profile).
    with tempfile.TemporaryDirectory(prefix="report-pdf-chrome-") as profile:
        out_pdf = Path(profile) / "out.pdf"
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={out_pdf}",
            html_url,
        ]
        if os.environ.get("CHROME_NO_SANDBOX", "1") == "1":
            cmd.insert(1, "--no-sandbox")
            cmd.insert(2, "--disable-dev-shm-usage")

        print(f"printing {HTML} -> {PDF}")
        print(f"  chrome: {chrome}")
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(
                f"Chrome print timed out after {timeout}s. "
                "Set CHROME_PDF_TIMEOUT higher if needed."
            ) from exc

        if proc.returncode != 0 or not out_pdf.exists():
            sys.stderr.write(proc.stdout or "")
            sys.stderr.write(proc.stderr or "")
            raise SystemExit(f"Chrome print failed (exit {proc.returncode})")

        shutil.copyfile(out_pdf, PDF)

    print(f"wrote {PDF}  ({PDF.stat().st_size / 1024:.0f} KB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
