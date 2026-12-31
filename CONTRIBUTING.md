# Contributing

Use Python 3.12 in a clean virtual environment. From the project root, install the test dependencies and run the suite.

```sh
python -m pip install ".[test,research]" "opencv-python-headless>=4.10,<5" ruff
python -m pytest -q
python -m ruff check .
```

Some tests skip when optional packages are absent. Install `python -m pip install ".[local]"` to exercise the PyTorch paths. The unit suite does not need external checkpoints. The [research archive](docs/history.md) describes additional datasets and reproduction steps. Raw benchmark images and prior local working directories are not included.

Keep feature changes focused. Add a regression test and report both recovered and lost matches when modifying the scanner. For bugs, include the platform, Python version, mode, command and a minimal synthetic example. Do not attach private images, scan reports, caches or credentials.

To check the offline report in a local Chrome installation, install Playwright with `python -m pip install playwright` and run `python tests/browser_review.py`. This exercises a full export and import at mobile and desktop widths.
