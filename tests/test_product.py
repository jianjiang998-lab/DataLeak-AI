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


def test_language_is_separate_from_data():
    import re
    from importlib.resources import files

    english = cli.report_template("en")
    assert '<html lang="en">' in english
    assert not re.search("[一-鿿]", english)
    catalog = json.loads(
        files("dataleak").joinpath("english.json").read_text(encoding="utf8")
    )
    assert all(label in cli.report_template("zh") for label in catalog)
    data = {"name": "待复核</script>", "images": [{"path": "test/完全相同.png"}]}
    rendered = [cli.render(data, lang) for lang in ("zh", "en")]
    for page in rendered:
        blob = page.split('id="data">')[1].split("</script>")[0]
        assert json.loads(blob) == data
        assert "\\u003c/script>" in blob
    assert re.findall("[0-9a-f]{64}", rendered[0]) == re.findall(
        "[0-9a-f]{64}", rendered[1]
    )
    with pytest.raises(ValueError):
        cli.render(data, "unknown")


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_demo_in_sync(lang):
    path = "demo.en.html" if lang == "en" else "demo.html"
    docs = Path(__file__).resolve().parents[1] / "docs"
    demo = (docs / "demo.html").read_text(encoding="utf8")
    data = json.loads(demo.split('id="data">')[1].split("</script>")[0])
    assert cli.render(data, lang) == (docs / path).read_text(encoding="utf8")


@pytest.mark.parametrize("rule", ["exact", "any", None])
def test_machine_summary_and_exit(photos, monkeypatch, capsys, rule):
    monkeypatch.chdir(photos)
    args = ["dataleak", ".", "--json", "--progress", "--open"]
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: True)
    if rule:
        args.extend(["--fail-on", rule])
    monkeypatch.setattr(sys, "argv", args)
    if rule:
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 1
    else:
        cli.main()
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["images"] == result["pairs"] == result["exact"] == 3
    assert result["pending"] == result["skipped"] == 0
    assert result["failed_checks"] == ([rule] if rule else [])
    assert Path(result["report"]).is_file() and Path(result["findings"]).is_file()
    assert "Reading images" in output.err


def test_skipped_and_combined_failure(photos, monkeypatch, capsys):
    (photos / "val" / "damaged.png").write_bytes(b"not an image")
    monkeypatch.chdir(photos)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dataleak", ".", "--json", "--fail-on", "any", "--fail-on-skipped"],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert exc.value.code == 1
    assert result["failed_checks"] == ["any", "skipped"] and result["skipped"] == 1
    assert Path(result["report"]).is_file()
