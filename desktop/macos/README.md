# DataLeak AI for Apple Silicon

The macOS 14+ preview runs classic and identical-file checks without a system Python installation. It does not ship the optional vision encoders. The app is ad hoc signed and has **not** been notarized by Apple. macOS may prevent it from opening. You can use the Python distribution or build locally.

1. Unzip the macOS archive. Open DataLeak AI and choose the parent folder of your dataset splits.
2. Choose **Classic** for near copies or **Identical files only** for larger collections. The language button controls the next report.
3. Select **Start scan**, then **Open report**. Export your JSON decisions before closing the browser.
4. **Reports folder** opens `~/Library/Application Support/DataLeak AI/Reports`. Reports are unique per scan and include private filenames and thumbnails. Manage old reports there.

## Local build

Use CPython 3.12 on Apple Silicon and the Swift command-line tools. From the repository root, run these commands in a fresh environment.

```sh
python3.12 -m venv .desktop-env
source .desktop-env/bin/activate
python -m pip install -r desktop/macos/requirements.txt
PYTHONPATH=src python desktop/macos/package.py dist
```

The build compiles SwiftUI, freezes the Python engine, copies notices, verifies the bundle signature and scans a small generated dataset with a Unicode path before creating a zip. A fresh install may need additional time on first launch. The bundled engine accepts only local files through the app. No Apple developer credentials or model weights are required to build it.
