from pathlib import Path
from typing import Any, Dict
from jinja2 import Environment, FileSystemLoader, select_autoescape
from playwright.sync_api import sync_playwright

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def render_report_html(report_data: Dict[str, Any]) -> str:
    """Render the HTML template with dynamic hotel report data."""
    template = env.get_template("report_template.html")
    return template.render(**report_data)


def generate_report_pdf(report_data: Dict[str, Any]) -> bytes:
    """Convert rendered HTML into exact A4 PDF bytes using Playwright Chromium."""
    html_content = render_report_html(report_data)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html_content, wait_until="networkidle")
        pdf_bytes = page.pdf(
            format="A4",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()
    return pdf_bytes