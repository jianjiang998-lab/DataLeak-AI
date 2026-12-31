import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from dataleak import __version__, cli
from dataleak.audit import audit


@pytest.fixture
def photos(tmp_path):
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
        Image.new("RGB", (20, 20), "red").save(tmp_path / split / "sample.png")
    return tmp_path


def test_default_naming_and_progress(photos, monkeypatch, capsys):
    monkeypatch.chdir(photos)
    for option, folder in [("--progress", "audit"), ("--quiet", "audit-2")]:
        monkeypatch.setattr(sys, "argv", ["dataleak", ".", option])
        cli.main()
        output = capsys.readouterr()
        assert ("Comparing across splits" in output.err) == (option == "--progress")
        assert str(photos / "reports" / folder / "report.html") in output.out
        assert __version__ in (photos / "reports" / folder / "report.html").read_text(
            encoding="utf8"
        )


def test_split_progress(photos):
    events = []
    audit(photos, progress=lambda *args: events.append(args))
    assert events[-1] == ("compare", 3, 3)


def test_collision_precedes_model_loading(photos, monkeypatch):
    report = photos / "report.html"
    report.write_text("keep")
    monkeypatch.setattr(cli, "audit", lambda *a, **kw: pytest.fail("started audit"))
    monkeypatch.setattr(sys, "argv", ["dataleak", str(photos), "--out", str(photos)])
    with pytest.raises(SystemExit):
        cli.main()
    assert report.read_text() == "keep"


def test_rollback_on_second_open(photos, monkeypatch):
    out = photos / "reports"
    original = Path.open

    def fail(self, *args, **kwargs):
        if self == out / "report.html":
            with original(self, "x") as f:
                f.write("racing writer")
        return original(self, *args, **kwargs)

    data = audit(photos)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail)
        with pytest.raises(FileExistsError):
            cli.write_report(data, out)
    assert not (out / "findings.json").exists()
    assert (out / "report.html").read_text() == "racing writer"


def test_packaged_demo():
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/demo.html").read_text(encoding="utf8")
    data = json.loads(text.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert cli.render(data) == text
    assert "__REPORT_ID__" not in text
