"""Render the localization and source comparison from the per-scope metrics."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANELS = [
    ("phase25/scenes", "25.5 · 新场景裁剪", "PHASE25"),
    ("phase25/stress", "25 · COCO 弱纹理", "PHASE25"),
    ("phase25/coco", "25 · COCO 开发组", "PHASE25"),
    ("phase24/stress", "24.5 · COCO 弱纹理", "PHASE24"),
    ("phase24/coco", "24 · COCO 空间核验", "PHASE24"),
    ("phase235/coco", "23.5 · COCO 实际面积", "PHASE23"),
    ("phase23/flowers", "23 · 花卉补查", "PHASE23"),
    ("phase23/pets", "23 · 宠物补查", "PHASE23"),
    ("phase23/scenes", "23 · 场景图补查", "PHASE23"),
    ("phase22/scenes", "22 · 场景图", "PHASE22"),
    ("phase22/flowers", "22 · 花卉回放", "PHASE22"),
    ("phase22/pets", "22 · 宠物回放", "PHASE22"),
    ("phase21/flowers", "21 · 花卉", "PHASE21"),
    ("phase21/pets", "21.5 · 宠物", "PHASE21"),
]


def render():
    groups = []
    for folder, label, doc in PANELS:
        with (ROOT / "research/results" / folder / "verified.csv").open() as f:
            rows = list(csv.DictReader(f))
        note = ""
        if doc == "PHASE22":
            note = (
                "三个版本均为完整扫描。场景图沿用第 17 阶段来源，重新模拟裁剪。"
                if folder.endswith("scenes")
                else "末行在已有结果上回放过滤规则。这组数据参与过规则选择。"
            )
        if doc == "PHASE23":
            note = (
                "首尾两行来自完整扫描。中间一行去掉补查结果。按实际像素计算面积。"
                if folder.endswith("coco")
                else "补查数量在同一批记录上回放。选用每张最多补查 5 个来源，末行展示所选配置。"
            )
            if not folder.endswith("coco"):
                rows.sort(key=lambda r: r["method"] == "extra5")
        if doc == "PHASE24":
            note = (
                "首尾两行来自完整扫描，中间一行在过滤前的记录上回放。"
                if folder.endswith("stress")
                else "对同一批 COCO 配对追加空间核验，末行为离线回放。"
            )
        if doc == "PHASE25":
            note = {
                "scenes": "首尾两行来自完整扫描，中间两行回放过滤前的记录。这组与第 22 阶段的来源互斥。",
                "stress": "v0.19.5、v0.24.5 为完整扫描，另两行是回放。该组未参与平移阈值选择。",
                "coco": "前两行来自完整扫描，后两行为回放。这组参与了平移阈值选择。",
            }[folder.split("/")[-1]]
        groups.append(
            {"folder": folder, "label": label, "doc": doc, "rows": rows, "note": note}
        )
    return (
        Path(__file__)
        .with_name("localization.html")
        .read_text()
        .replace(
            "__DATA__",
            json.dumps(groups, separators=(",", ":"), ensure_ascii=False).replace(
                "<", "\\u003c"
            ),
        )
    )


if __name__ == "__main__":
    (ROOT / "docs/localization.html").write_text(render())
