"""Build the Apple Silicon desktop bundle from a private build environment."""

import importlib.metadata
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from dataleak import __version__


def run(*args, **kw):
    return subprocess.run(args, check=True, **kw)


def notices(root, dest):
    dest.mkdir()
    for name in ["LICENSE", "NOTICE.md"]:
        shutil.copyfile(root / name, dest / name)
    shutil.copyfile(
        Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", dest / "Python.txt"
    )
    for name in ["numpy", "scipy", "pillow", "packaging", "pyinstaller"]:
        dist = importlib.metadata.distribution(name)
        target = dest / f"{name}-{dist.version}"
        for item in dist.files:
            if not item.parts[0].endswith(".dist-info"):
                continue
            rel = Path(*item.parts[1:])
            if not rel.parts[0].lower().startswith(("license", "copying")):
                continue
            file = target / rel
            file.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(dist.locate_file(item), file)
        if not target.exists():
            raise RuntimeError(f"Missing notices for {name}")


def bundle(root, stage, engine, binary, icon):
    app = stage / "DataLeak AI.app"
    contents = app / "Contents"
    res = contents / "Resources"
    exe = contents / "MacOS" / "DataLeak"
    exe.parent.mkdir(parents=True)
    res.mkdir()
    shutil.copy2(binary, exe)
    shutil.copytree(engine, res / "Engine", symlinks=True)
    shutil.copyfile(icon, res / "AppIcon.icns")
    notices(root, res / "Licenses")
    props = {
        "CFBundleName": "DataLeak AI",
        "CFBundleDisplayName": "DataLeak AI",
        "CFBundleIdentifier": "io.github.jianjiang998-lab.dataleak",
        "CFBundleExecutable": "DataLeak",
        "CFBundlePackageType": "APPL",
        "CFBundleIconFile": "AppIcon",
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "NSPrincipalClass": "NSApplication",
        "NSHumanReadableCopyright": "DataLeak AI contributors",
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(props))
    run("codesign", "--force", "--sign", "-", "--timestamp=none", app)
    run("codesign", "--verify", "--deep", "--strict", app)
    return app


def build(directory):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("Use an Apple Silicon Mac")
    directory.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parent
    root = src.parents[1]
    dest = directory / f"DataLeak-AI-v{__version__}-macOS-arm64.zip"
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as path:
        stage = Path(path)
        iconset = stage / "AppIcon.iconset"
        iconset.mkdir()
        run("swift", src / "Icon.swift", iconset)
        run("iconutil", "--convert", "icns", iconset)
        binary = stage / "DataLeak"
        run(
            "swiftc",
            "-swift-version",
            "5",
            "-O",
            "-parse-as-library",
            "-target",
            "arm64-apple-macosx14.0",
            src / "Desk.swift",
            "-o",
            binary,
        )
        run(
            sys.executable,
            "-m",
            "PyInstaller",
            "--onedir",
            "--name",
            "DataLeakEngine",
            "--collect-data",
            "dataleak",
            "--exclude-module",
            "torch",
            "--exclude-module",
            "cv2",
            "--exclude-module",
            "sklearn",
            "--exclude-module",
            "tkinter",
            "--exclude-module",
            "timm",
            "--exclude-module",
            "torchvision",
            src / "runner.py",
            cwd=stage,
            env={**os.environ, "PYTHONPATH": str(root / "src")},
        )
        app = bundle(
            root, stage, stage / "dist/DataLeakEngine", binary, stage / "AppIcon.icns"
        )
        smoke(app, stage)
        run("ditto", "-c", "-k", "--keepParent", app, dest)


def smoke(app, stage):
    from PIL import Image

    sample = stage / "示例 dataset"
    pixels = Image.frombytes("L", (32, 32), bytes(range(256)) * 4)
    for split in ("test", "train"):
        (sample / split).mkdir(parents=True)
        pixels.save(sample / split / "照片.png")
    result = run(
        app / "Contents/MacOS/DataLeak",
        "--self-test",
        sample,
        stage / "report",
        stdout=subprocess.PIPE,
        text=True,
        timeout=180,
    )
    data = json.loads(result.stdout)
    assert data["images"] == 2 and data["exact"] == 1
    assert "Export review" in Path(data["report"]).read_text(encoding="utf8")
    print("Desktop smoke passed", data["version"])


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
