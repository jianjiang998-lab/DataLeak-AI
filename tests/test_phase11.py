import numpy as np
import pytest

from dataleak import cascade, joint, micro


def test_network_parameters_and_topk_on_small_galleries():
    assert sum((w - 3) ** 2 for w in joint.FINE) < np.iinfo(np.int16).max
    for n in (1, 8, 41):
        banks = []
        for i in range(2):
            bank = cascade.Winners(n, 2)
            bank.location.fill(0)
            bank.rotation.fill(0)
            bank.score[:] = np.random.default_rng(1102 + i).random((n, 2))
            banks.append(bank)
        ranks = {
            k: (np.tile(np.arange(min(n, 32)), (5, 1)),)
            for k in ("global", "tile", "trained", "patch")
        }
        records = list(joint.order(banks, ranks, n, [n + 2, n + 4]))
        for j, q, g, lists, perm, score, linear, mlp in records:
            assert q == [n + 2, n + 4][j]
            assert np.isfinite(score).all() and np.all(np.diff(score[perm]) <= 0)
            assert set(g) == set(lists[0]).union(lists[1])
            np.testing.assert_allclose(score, (linear + mlp) * 0.5)


def test_flat_channels_and_layout_geometry():
    b = cascade.Winners(3, 1)
    b.score.fill(1)
    b.location.fill(0)
    b.rotation.fill(0)
    ids = np.arange(3)
    x = joint.features(ids, [ids] * 6, [b, b], 0)
    assert x.shape == (3, 31) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:, 0], 1.0 / (1 + ids))
    np.testing.assert_allclose(x[:, 30], 0)
    assert (x[:, 28] > 0).all()
    scores = joint.logits(x)
    for p in scores:
        assert np.isfinite(p).all()


def test_scene_rejection_does_not_discard_multi_source_crop():
    def full(g, j, shift, corr):
        quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]) + [shift, 0.0]
        return {
            "a": g,
            "b": j,
            "kind": "rectified",
            "registration": {"quad": quad.tolist(), "gray": corr, "detail": corr},
        }

    anchor = full(1, 10, 0.0, 0.973)
    wrong = full(2, 10, 0.27, 0.984)
    shifted = full(3, 11, 0.27, 0.984)
    very_strong = full(4, 10, 0.27, 0.998)
    exact = {"a": 5, "b": 10, "kind": "exact"}
    assert joint.filter_scene([anchor, wrong, shifted, exact, very_strong]) == [
        anchor,
        shifted,
        exact,
        very_strong,
    ]
    assert joint.filter_scene([wrong]) == [wrong]


def test_no_extra_pass_for_resolved_queries(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Unnecessary gallery pass")

    monkeypatch.setattr(micro, "bank", fail)
    pairs = [{"a": 0, "b": 1, "kind": "exact"}]
    assert joint.run([], np.zeros(2), 1, [], "cpu", pairs, [], {}) == (pairs, set())


def test_crop_rejection_does_not_use_rank_alone():
    s = np.zeros(37)
    s[28] = 0.95
    r = {"descriptor": "chroma", "joint_rank": 1, "joint_logit": 1}
    assert list(joint.gate([(r, s)]))
    s[32] = 0.18
    s[28] = 0.4
    assert not list(micro.rescue(joint.gate([(r, s)])))
    assert not list(joint.gate([({**r, "joint_rank": 10}, s)]))


def test_published_joint_results_reconcile():
    import csv
    import json

    from research.phase11.report import RESULTS, ROOT, render

    def load(name):
        with (RESULTS / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    assert render() == (ROOT / "docs/joint.html").read_text()
    posts = json.loads((ROOT / "research/phase11/posts.json").read_text())
    assert len({i for a in posts.values() for i in a["ids"]}) == 147
    for name, details in [("real", "real_pairs"), ("verified", "pairs")]:
        pairs = load(details)
        for r in load(name):
            subset = [
                p
                for p in pairs
                if p["dataset"] == r["dataset"]
                and r["scope"] in ("all", p["kind"], p["band"])
            ]
            n = sum(int(p["truth"]) for p in subset)
            hits = [p for p in subset if int(p[r["method"]])]
            tp = sum(int(p["truth"]) for p in hits)
            assert (
                int(r["tp"]) == tp
                and int(r["fn"]) == n - tp
                and len(hits) - tp == int(r["fp"])
            )
    pairs = load("pairs")
    assert sum(int(p["truth"]) for p in pairs) == 480
    for r in load("retrieval"):
        sub = [
            p
            for p in pairs
            if p["truth"] == "1" and r["scope"] in ("all", p["band"], p["kind"])
        ]
        assert len(sub) == int(r["positives"])
        assert sum(int(p[r["method"] + "_candidate"]) for p in sub) == int(r["found"])
    for p in pairs:
        for k in ["robust", "joint"]:
            assert int(p[k]) <= int(p[k + "_candidate"])
        assert sorted(
            int(p[k + "_candidate"]) for k in ["first", "both", "ranked", "joint"]
        ) == [int(p[k + "_candidate"]) for k in ["first", "both", "ranked", "joint"]]
    for r in load("top8"):
        assert int(r["candidates"]) == 8 * int(r["queries"])
