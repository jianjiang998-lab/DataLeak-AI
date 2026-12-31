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

## Reports and distribution

When editing visible report text, keep the corresponding complete text runs in `src/dataleak/english.json` in sync. Run `python tools/update_demos.py` with the package installed in editable mode, then `python tests/browser_review.py` with Playwright and Chrome installed.

Build both distributions with `uv build` in a clean checkout. Check them with `python -m twine check --strict dist/*`. Publish the wheel, sdist and SHA256SUMS.txt alongside the source zip and both demos on the matching GitHub release. The manual PyPI workflow accepts a published version tag and verifies its attached packages by default. To publish, configure the PyPI trusted publisher for the repository, workflow `publish-pypi.yml` and environment `pypi`, then run that workflow on the tag with publishing enabled. Never commit tokens.
