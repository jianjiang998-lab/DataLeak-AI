"""Capture public Flickr posts in a clean, signed-out Chrome session."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

URL = "https://www.flickr.com/photos/nasacommons/"


def capture(folder, ids, viewport=None, url=URL):
    folder.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(
            viewport=viewport or {"width": 1120, "height": 850}, locale="en-US"
        )
        p = ctx.new_page()
        p.set_default_timeout(14000)
        p.goto(url, wait_until="domcontentloaded", timeout=30000)
        try:
            p.get_by_role("button", name="Reject Non-Essential").first.click(
                timeout=6000
            )
        except Error:
            if p.get_by_text("Storage Preferences", exact=True).first.is_visible():
                raise
        if not ids:
            source = (
                Path(__file__).resolve().parents[1] / "results/phase55/sources.json"
            )
            ids = [
                r["source"].split("_")[1]
                for r in json.loads(source.read_text())
                if r["kind"] == "screenshot"
            ]
        if any(not key.isdigit() for key in ids):
            raise ValueError("Expected numeric Flickr IDs")
        print(len(ids), flush=True)
        for key in ids:
            if len(list(folder.glob("*.json"))) >= 24:
                break
            if (folder / (key + ".json")).exists():
                continue
            try:
                post = url + key + "/"
                p.goto(post, wait_until="domcontentloaded", timeout=26000)
                p.wait_for_function(
                    "() => Array.from(document.querySelectorAll('img.main-photo')).some(e=>e.naturalWidth>=350 && e.getBoundingClientRect().width>320 && !e.classList.contains('is-hidden'))"
                )
                p.wait_for_timeout(1050)
                if p.get_by_text("Storage Preferences", exact=True).first.is_visible():
                    raise ValueError("consent overlay")
                views = p.locator("img.main-photo").evaluate_all(
                    """a=>a.filter(e=>!e.classList.contains('is-hidden') && e.naturalWidth>320 && e.getBoundingClientRect().width>320).map(e=>[e.currentSrc,e.naturalWidth,e.getBoundingClientRect().toJSON()])"""
                )
                src, width, box = max(views, key=lambda x: x[1])
                if "/" + key + "_" not in src or box["height"] < 140:
                    raise ValueError("wrong image")
                r = ctx.request.get(src)
                if not r.ok or not r.body().startswith(b"\xff\xd8"):
                    raise ValueError("unavailable source")
                (folder / (key + ".jpg")).write_bytes(r.body())
                p.screenshot(
                    path=folder / (key + "-screen.jpg"), type="jpeg", quality=92
                )
                (folder / (key + ".json")).write_text(
                    json.dumps({"post": post, "image": src, "width": width, "box": box})
                )
                print(key, width, flush=True)
            except (Error, ValueError) as e:
                print(key, str(e)[:120], flush=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("ids", nargs="*")
    a = parser.parse_args()
    capture(a.folder, a.ids)
