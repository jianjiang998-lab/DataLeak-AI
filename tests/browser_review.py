"""Run with python tests/browser_review.py after installing Playwright and Chrome."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(page):
    assert page.locator(".item").count() == 24
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.select_option("#filter", "pending")
    initial = page.locator(".item").count()
    page.locator("h1").click()
    page.keyboard.press("y")
    assert page.locator(".item").count() == initial - 1
    page.locator("#undo").click()
    page.select_option("#filter", "pending")
    assert page.locator(".item").count() == initial
    page.select_option("#filter", "all")
    page.locator("#query").fill("missing file")
    assert not page.locator(".item").count()
    page.locator("#query").fill("")
    page.select_option("#filter", "pending")
    page.locator("[data-set=no]").click()
    with page.expect_download() as download:
        page.locator("#save").click()
    saved = json.loads(download.value.path().read_text(encoding="utf8"))
    assert len(saved["reviews"]) == 24
    assert sum(x["status"] == "no" for x in saved["reviews"]) == 1
    page.reload()

    def upload(value):
        page.locator("#file").set_input_files(
            {
                "name": "review.json",
                "mimeType": "application/json",
                "buffer": json.dumps(value).encode(),
            }
        )

    upload(saved)
    page.wait_for_selector("#feedback[data-error=false]")
    assert page.evaluate("states.filter(x=>x==='no').length") == 1
    upload({**saved, "reportId": "another"})
    page.wait_for_selector("#feedback[data-error=true]")
    assert page.evaluate("states.filter(x=>x==='no').length") == 1
    page.evaluate("document.getElementById('feedback').dataset.error=''")
    saved["reviews"][-1]["right"] = "unrelated"
    upload(saved)
    page.wait_for_selector("#feedback[data-error=true]")
    assert page.evaluate("states.filter(x=>x==='no').length") == 1
    for name in ["study", "visionStudy", "review"]:
        page.locator("#" + name + "Tab").click()
        assert page.locator("#" + name).is_visible()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        errors = []
        for width in (375, 1280):
            page = browser.new_page(
                viewport={"width": width, "height": 844}, offline=True
            )
            page.set_default_timeout(4000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((Path(__file__).resolve().parents[1] / "docs/demo.html").as_uri())
            verify(page)
            assert not errors, errors
            page.close()
            print(width, "passed")
        browser.close()
