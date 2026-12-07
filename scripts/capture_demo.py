import os
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_URL = os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:5000")
OUTPUT_DIR = Path(os.environ.get("DEMO_OUTPUT_DIR", "artifacts/demo"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with sync_playwright() as playwright:
    browser = playwright.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)

    page.goto(BASE_URL, wait_until="networkidle")
    page.screenshot(path=str(OUTPUT_DIR / "01-search-home.png"), full_page=True)

    page.get_by_label("Top Results").select_option("10")
    page.locator('input[name="query"]').fill("music")
    page.get_by_role("button", name="Search").click()
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(OUTPUT_DIR / "02-search-results.png"), full_page=True)

    document_link = page.locator("a.doc-link").first
    if document_link.count():
        document_link.click()
        page.wait_for_load_state("networkidle")
        page.screenshot(path=str(OUTPUT_DIR / "03-document-view.png"), full_page=True)

    page.goto(BASE_URL, wait_until="networkidle")
    page.locator('input[name="query"]').fill("music")
    page.locator('input[name="use_expansion"]').check()
    page.get_by_role("button", name="Search").click()
    page.wait_for_load_state("networkidle")
    page.screenshot(path=str(OUTPUT_DIR / "04-query-expansion.png"), full_page=True)

    browser.close()

print(f"Demo screenshots saved to {OUTPUT_DIR.resolve()}")
