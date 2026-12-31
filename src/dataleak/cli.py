import argparse
import hashlib
import json
import re
import sys
import webbrowser
from contextlib import ExitStack
from importlib.resources import files
from itertools import count
from pathlib import Path
from time import monotonic

from . import __version__
from .audit import audit
from .modes import ENCODERS


def report_template(lang):
    package = files("dataleak")
    source = package.joinpath("report.html").read_text(encoding="utf-8")
    if lang == "zh":
        return source
    if lang != "en":
        raise ValueError(f"Unknown report language: {lang}")
    catalog = json.loads(package.joinpath("english.json").read_text(encoding="utf-8"))

    # Only replace complete static text runs. Never translate paths or JSON.
    def translate(match):
        text = match[0]
        key = text.strip(" ")
        if key not in catalog:
            return text
        return text.replace(key, catalog[key], 1)

    return re.sub(r"""[^<>"'`\n]+""", translate, source)


def render(data, lang="zh"):
    # Never put untrusted paths directly into HTML or executable JavaScript.
    blob = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return (
        report_template(lang)
        .replace("__VERSION__", __version__)
        .replace("__REPORT_ID__", hashlib.sha256(blob.encode()).hexdigest())
        .replace("__DATA__", blob)
    )


def output_dir(requested):
    if requested is not None:
        return requested
    for n in count(1):
        dest = Path("reports") / ("audit" if n == 1 else f"audit-{n}")
        if not dest.exists() and not dest.is_symlink():
            return dest


def check_output(out):
    if out.exists() and not out.is_dir():
        raise ValueError(f"Expected an output folder, got {out}")
    for name in ("report.html", "findings.json"):
        dest = out / name
        if dest.exists() or dest.is_symlink():
            raise ValueError(
                f"Output already exists at {dest}. Choose a new --out directory."
            )


def write_report(data, out, lang="zh"):
    check_output(out)
    out.mkdir(parents=True, exist_ok=True)
    report = out / "report.html"
    results = out / "findings.json"
    compact = {
        **data,
        "images": [
            {k: v for k, v in s.items() if k != "thumb"} for s in data["images"]
        ],
    }
    compact.pop("previews", None)
    html = render(data, lang)
    with ExitStack() as cleanup:
        for path, content in [
            (
                results,
                json.dumps(compact, indent=2, ensure_ascii=False, allow_nan=False),
            ),
            (report, html),
        ]:
            with path.open("x", encoding="utf8") as file:
                cleanup.callback(path.unlink, missing_ok=True)
                file.write(content)
        cleanup.pop_all()
    return report


def reporter(enabled):
    last = {}

    def update(stage, current=0, total=None):
        if not enabled:
            return
        if stage in last and total != current and monotonic() - last[stage] < 0.5:
            return
        last[stage] = monotonic()
        name = {
            "read": "Reading images",
            "compare": "Comparing across splits",
            "vision": "Running vision checks",
            "save": "Writing report",
        }[stage]
        suffix = f" {current:,}" if current else ""
        if total:
            suffix += f" / {total:,}"
        print(name + suffix, file=sys.stderr, flush=True)

    return update


def main():
    parser = argparse.ArgumentParser(
        description="Audit train/val/test folders for image overlap.",
        epilog="Example: dataleak ./dataset --progress --open",
    )
    parser.add_argument(
        "--lang",
        choices=("zh", "en"),
        default="zh",
        help="Offline report language (default: zh).",
    )
    parser.add_argument(
        "--version", action="version", version=f"DataLeak AI {__version__}"
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Parent folder containing at least two of train, val and test.",
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the local report after scanning."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print one JSON summary to stdout. Progress stays on stderr.",
    )
    parser.add_argument(
        "--fail-on",
        choices=("exact", "any"),
        help="After writing the report, exit 1 on exact copies or on any match.",
    )
    parser.add_argument(
        "--fail-on-skipped",
        action="store_true",
        help="After writing the report, exit 1 if any file could not be read.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--progress",
        action="store_true",
        default=None,
        help="Print scan progress on stderr (automatic in a terminal).",
    )
    group.add_argument(
        "--quiet", action="store_false", dest="progress", help="Hide scan progress."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New output folder (default: reports/audit, audit-2, ...).",
    )
    parser.add_argument("--radius", type=int, default=12)
    parser.add_argument("--min-corr", type=float, default=0.975)
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable mirror checks in the classical pass only.",
    )
    parser.add_argument(
        "--no-geometry",
        action="store_true",
        help="Disable geometry checks in the classical pass only.",
    )
    parser.add_argument(
        "--encoder",
        choices=ENCODERS,
        default="classic",
        help="Default: classic (no models). Use exact for identical files up to 100,000 images. For photos use dinov2 or clip. For screenshots use efficient, for extreme crops use native or extended (two additional candidates). For these local modes install .[local] and use --download once.",
    )
    parser.add_argument(
        "--device", choices=["auto", "mps", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--model-dir", type=Path, default=Path(".models"))
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow missing weights to be downloaded once.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Opt in to a persistent local cache outside the dataset for efficient, tiny, priority, micro, robust, joint, precise, consensus, footprint, shear, native and extended.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dino-min", type=float, default=0.98)
    parser.add_argument("--clip-min", type=float, default=0.98)
    args = parser.parse_args()
    try:
        root = args.root.expanduser()
        if not root.is_dir():
            raise ValueError(f"Dataset folder not found: {root}")
        out = output_dir(args.out.expanduser() if args.out else None)
        check_output(out)
        progress = reporter(
            sys.stderr.isatty() if args.progress is None else args.progress
        )
        data = audit(
            root,
            progress=progress,
            encoder=args.encoder,
            device=args.device,
            model_dir=args.model_dir,
            download=args.download,
            batch_size=args.batch_size,
            cache_dir=args.cache_dir,
            dino_min=args.dino_min,
            clip_min=args.clip_min,
            radius=args.radius,
            min_corr=args.min_corr,
            mirror=not args.no_mirror,
            geometry=not args.no_geometry,
        )
        progress("save")
        report = write_report(data, out, args.lang)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    exact = sum(pair["kind"] == "exact" for pair in data["pairs"])
    reasons = []
    if args.fail_on == "exact" and exact:
        reasons.append("exact")
    if args.fail_on == "any" and data["pairs"]:
        reasons.append("any")
    if args.fail_on_skipped and data["skipped"]:
        reasons.append("skipped")
    if args.json:
        summary = {
            "schema": 1,
            "version": __version__,
            "encoder": args.encoder,
            "images": len(data["images"]),
            "pairs": len(data["pairs"]),
            "exact": exact,
            "pending": len(data["pairs"]) - exact,
            "skipped": len(data["skipped"]),
            "report": str(report.resolve()),
            "findings": str((out / "findings.json").resolve()),
            "failed_checks": reasons,
        }
        print(json.dumps(summary, allow_nan=False))
    else:
        print(
            f"{len(data['images'])} images | {len(data['pairs'])} pairs | {len(data['skipped'])} skipped"
        )
        if "cache" in data["settings"]:
            stats = data["settings"]["cache"]
            print(
                f"Cache: {stats['reused_queries']} queries reused, {stats['new_queries']} recomputed, {stats['encoded_images']} images encoded, {stats['loaded_features']} features loaded"
            )
        for key, stats in data["settings"].get("encoders", {}).items():
            print(
                f"{key} ({stats['device']}): {stats['images_s']} images/s, {stats['extract_s']} s extraction"
            )
        if "local" in data["settings"]:
            loc = data["settings"]["local"]
            print(
                f"Local matching: {loc['tested']} candidates, {loc['added']} added, {loc['seconds']} s"
            )
        if "geometry_branch" in data["settings"]:
            g = data["settings"]["geometry_branch"]
            print(
                f"RootSIFT: {g['tested']} checks, {g['added']} added, {g['seconds']} s"
            )
        print(report.resolve())
    if args.open:
        try:
            opened = webbrowser.open(report.resolve().as_uri())
        except (webbrowser.Error, OSError):
            opened = False
        if not opened:
            print(
                "Could not open the browser. Open the HTML report manually.",
                file=sys.stderr,
            )
    if reasons:
        if not args.json:
            print("Scan checks failed: " + ", ".join(reasons), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
