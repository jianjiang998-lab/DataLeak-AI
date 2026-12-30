import argparse
import json
from importlib.resources import files
from pathlib import Path

from .audit import audit


def render(data):
    # Never put untrusted paths directly into HTML or executable JavaScript.
    blob = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return (
        files("dataleak")
        .joinpath("report.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", blob)
    )


def write_report(data, out):
    out.mkdir(parents=True, exist_ok=True)
    report = out / "report.html"
    results = out / "findings.json"
    if any(p.exists() or p.is_symlink() for p in (report, results)):
        raise ValueError("Output already exists. Choose a new --out directory.")
    compact = {
        **data,
        "images": [
            {k: v for k, v in s.items() if k != "thumb"} for s in data["images"]
        ],
    }
    compact.pop("previews", None)
    html = render(data)
    with results.open("x", encoding="utf-8") as file:
        json.dump(compact, file, indent=2, ensure_ascii=False)
    with report.open("x", encoding="utf-8") as file:
        file.write(html)
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Audit train/val/test folders for image overlap."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports/audit"))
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
        choices=[
            "classic",
            "dinov2",
            "clip",
            "both",
            "fusion",
            "local",
            "hybrid",
            "adaptive",
            "adaptive-glue",
            "generalize",
            "generalize-angle",
            "rectify",
            "retrieve",
            "efficient",
            "tiny",
            "priority",
            "micro",
            "robust",
            "joint",
            "precise",
            "consensus",
            "footprint",
            "shear",
            "native",
        ],
        default="classic",
        help="Add trained encoders to classical checks. Both requires agreement. Fusion and local use the frozen v0.3 classifier. Local also checks crops. Hybrid adds RootSIFT. Adaptive scores multiscale candidates, adaptive-glue also uses LightGlue. Generalize uses the phase 5 scorer, generalize-angle adds four rotated views. Rectify adds affine and projective registration using learned and ratio matches. Retrieve expands the candidate pool with DINOv2 patch tokens, SuperPoint, DISK and a trained descriptor. Efficient ranks four branches and verifies geometry and embedded photos. Tiny adds fine-grained rotation search and photometric alignment. Priority flags ambiguous cropped matches without dropping them. Micro adds a learned small-window descriptor and rejects ambiguous matches. Robust retries missed colour-shifted crops and compares full-frame overlap. Joint ranks paired local descriptors and retries fine windows. Native retries tiny crops across the gallery and rejects ambiguous locations. Install the local extras and use --download on first use.",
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
        help="Opt in to a persistent local cache outside the dataset for efficient, tiny, priority, micro, robust, joint, precise, consensus, footprint, shear and native.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dino-min", type=float, default=0.98)
    parser.add_argument("--clip-min", type=float, default=0.98)
    args = parser.parse_args()
    try:
        data = audit(
            args.root,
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
        report = write_report(data, args.out)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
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
        print(f"RootSIFT: {g['tested']} checks, {g['added']} added, {g['seconds']} s")
    print(report.resolve())


if __name__ == "__main__":
    main()
