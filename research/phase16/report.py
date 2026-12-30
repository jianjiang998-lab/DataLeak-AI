"""Build a self-contained, query-level comparison, without external images or scripts."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def render():
    sources = [
        (
            "20 · 只测极小裁剪",
            "phase18/extreme",
            "extreme",
            "PHASE20",
            "图库 800 张。花卉来源只保留原图面积的 0.10% 至 0.50%。",
        ),
        (
            "17 · 真实场景回归",
            "phase17",
            "real",
            "PHASE17",
            "图库 2,000 张。改进集中于历史截图。43 张新增截图中两版均找回 28 个库内来源。",
        ),
        (
            "18 · 错切校正",
            "phase18/mixed",
            "mixed",
            "PHASE18",
            "图库 1,000 张。仅为未匹配查询补充新候选。前 1 至 8 个位置由窗口回放得到。",
        ),
        (
            "16 · 宠物照片",
            "phase16/pets",
            "pets",
            "PHASE16",
            "图库 1,000 张。重试不同角度和尺度，候选集合保持不变。",
        ),
        (
            "16.5 · 花卉照片",
            "phase16/flowers",
            "flowers",
            "PHASE16",
            "图库 1,200 张。复用宠物组的阈值，另取花卉来源。",
        ),
        (
            "15.5 · 严格条件",
            "phase155",
            "test",
            "PHASE155",
            "图库 1,200 张。宽松版使用原始窗口回放，严格版另做完整扫描。",
        ),
        (
            "15 · 低对比度",
            "phase15",
            "test",
            "PHASE15",
            "图库 2,000 张。低对比度补报仍有误报。",
        ),
        (
            "14.5 · 原图尺度",
            "phase145",
            "ref",
            "PHASE145",
            "图库 1,600 张。根据原图区域的大小检查细节。",
        ),
    ]
    data = []
    for title, folder, key, doc, note in sources:
        with (ROOT / "research/results" / folder / "verified.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["dataset"] == key]
        assert rows
        stages = []
        if folder.startswith("phase18/"):
            with (ROOT / "research/results" / folder / "stages.csv").open() as f:
                stages = list(csv.DictReader(f))
        data.append(
            {
                "stages": stages,
                "title": title,
                "doc": doc,
                "folder": folder,
                "note": note,
                "rows": rows,
            }
        )
    template = Path(__file__).with_name("scale.html").read_text()
    return template.replace(
        "__DATA__",
        json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace(
            "<", "\\u003c"
        ),
    )


if __name__ == "__main__":
    (ROOT / "docs/scale.html").write_text(render())
