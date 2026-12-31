"""Regenerate both standalone reports from the checked-in public example."""

import json
from pathlib import Path

from dataleak.cli import render


def main():
    docs = Path(__file__).resolve().parents[1] / "docs"
    source = (docs / "demo.html").read_text(encoding="utf8")
    data = json.loads(source.split('id="data">')[1].split("</script>")[0])
    for lang, name in (("zh", "demo.html"), ("en", "demo.en.html")):
        (docs / name).write_text(render(data, lang), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
