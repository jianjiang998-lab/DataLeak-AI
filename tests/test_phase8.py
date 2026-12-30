from types import SimpleNamespace

import numpy as np
import pytest

from dataleak import audit, budget, cache, embeddings


def test_checksum_failure_is_a_miss_and_entries_are_isolated(tmp_path):
    with cache.store(tmp_path / "cache", tmp_path / "images") as db:
        cache.put(db, b"key", b"good")
        cache.put(db, b"other", b"kept")
        assert cache.get(db, b"key") == b"good"
        db.execute("UPDATE entries SET value=? WHERE k=?", (b"broken", b"key"))
        assert cache.get(db, b"key") is None
        assert cache.get(db, b"other") == b"kept"
        assert cache.get(db, b"absent") is None
    with (
        pytest.raises(ValueError, match="outside"),
        cache.store(tmp_path / "images/cache", tmp_path / "images"),
    ):
        pass
    with pytest.raises(ValueError, match="supports"):
        audit.audit(tmp_path, encoder="classic", cache_dir=tmp_path / "cache")


def test_not_a_database_does_not_overwrite_files(tmp_path):
    data = tmp_path / "dataleak-v1.sqlite3"
    data.write_bytes(b"unrelated file data" * 120)
    with (
        pytest.raises(ValueError, match="Local cache"),
        cache.store(tmp_path, tmp_path / "images"),
    ):
        pass
    assert data.read_bytes() == b"unrelated file data" * 120


def test_index_rebasing_is_non_mutating():
    pair = {"a": 2, "b": 5, "registration": {"q": 5, "g": 2}}
    assert cache.rebase(pair, 9) == {"a": 2, "b": 9, "registration": {"q": 9, "g": 2}}
    assert pair["registration"]["q"] == 5


def test_feature_cache_for_repeated_images_and_corruption(tmp_path, monkeypatch):
    calls = []

    def fake(paths, key, dense_sink):
        calls.append(list(paths))
        dense_sink[0 : len(paths)] = np.stack(
            [np.full((16, 16, 384), i) for i in paths]
        )
        return np.array([np.full(384, i) for i in paths]), {}

    monkeypatch.setattr(embeddings, "encode", fake)
    ids = [0, 1, 2]
    items = [SimpleNamespace(digest=d) for d in ("a", "b", "a")]
    with cache.store(tmp_path / "cache", tmp_path / "in") as db:
        for expected in (2, 0, 1):
            if expected == 1:
                db.execute(
                    "UPDATE entries SET checksum=? WHERE k=?",
                    (b"broken", cache.digest([b"namespace", b"image", b"a"])),
                )
            dense = np.zeros((3, 16, 16, 384), np.float16)
            vectors = np.zeros((3, 384), np.float32)
            assert (
                cache.load_vectors(
                    db, b"namespace", [2, 3, 2], items, ids, vectors, dense, {}
                )
                == expected
            )
            assert list(vectors[:, 0]) == [2, 3, 2]
            assert list(dense[:, 0, 0, 0]) == [2, 3, 2]
    assert calls == [[2, 3], [2]]


def test_cache_split_pairs_and_invalidation(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    monkeypatch.setattr(cache, "profile", lambda device, batch: b"profile")

    def fake(paths, key, dense_sink, **options):
        dense_sink[: len(paths)] = np.zeros((len(paths), 16, 16, 384))
        return np.ones((len(paths), 384)), {}

    def group(paths, arr, n, device, exact, ratios, counts):
        counts.update({j: (1, 1) for j in range(n, len(paths))})
        return [
            {"a": 0, "b": j, "kind": "rectified", "registration": {"g": 0, "q": j}}
            for j in range(n, len(paths))
        ], {}

    monkeypatch.setattr(embeddings, "encode", fake)
    monkeypatch.setattr(budget, "group", group)

    def run(keys):
        items = [
            SimpleNamespace(digest=d, path=d, split=s)
            for d, s in zip(keys, ["train", "val", "test", "test"], strict=False)
        ]
        hits, settings = cache.scan(
            tmp_path / "data",
            items,
            [],
            np.empty((len(items), 16, 16, 384), np.float16),
            "efficient",
            tmp_path / "cache",
            batch_size=4,
            device="cpu",
        )
        assert len(hits) == len(keys) * 2 - 3
        return settings["cache"]

    assert run("abc")["new_queries"] == 3
    assert run("abc")["reused_queries"] == 3
    assert run("abdc") == {
        "new_queries": 2,
        "reused_queries": 3,
        "encoded_images": 1,
        "loaded_features": 2,
    }
    assert run("abcd")["reused_queries"] == 5
    assert run("xbcd")["new_queries"] == 3


def test_cache_measurements_and_dashboard():
    import csv
    from pathlib import Path

    from research.phase8.report import render

    root = Path(__file__).resolve().parents[1]
    for name in ("large", "benchmark"):
        with (root / f"research/results/phase8/{name}.csv").open() as f:
            rows = {r["task"]: r for r in csv.DictReader(f)}
        assert rows["cold"]["pairs"] == rows["warm"]["pairs"]
        assert (
            rows["cold"]["computed"]
            == rows["warm"]["reused"]
            == rows["append"]["reused"]
        )
        assert rows["warm"]["new"] == "0"
        assert rows["append"]["computed"] == rows["append"]["new"] == "8"
    assert rows["gallery_change"]["reused"] == "0"
    assert rows["gallery_change"]["pairs"] == rows["gallery_fresh"]["pairs"]
    assert (root / "docs/index.html").read_text(encoding="utf8") == render()
