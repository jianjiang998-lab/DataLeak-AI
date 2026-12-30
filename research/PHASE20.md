# 20 · 仅保留 0.10% 至 0.50% 面积

[分组结果](results/phase18/extreme/verified.csv) · [候选去向](results/phase18/extreme/stages.csv) · [完整配对](results/phase18/extreme/pairs.csv) · [配对区间](results/phase18/extreme/summary.json)

800 张花卉图库，360 个新查询来源，库内外各 180 个。每个面积段均含 60 个正例和 60 个负例。程序生成复合编辑，半数追加变形、偏色和压缩。面积档是取整前目标。历史来源排除列表见准备脚本。沿用第 18 阶段参数，不使用本轮标签调整阈值。

|保留面积百分比|正样本|入围|最终命中|误报对|
|---|---:|---:|---:|---:|
|全部|180|131 → 145|83 → 87|0 → 0|
|0.10-0.20|60|28 → 37|10 → 11|0 → 0|
|0.20-0.35|60|50 → 53|34 → 36|0 → 0|
|0.35-0.50|60|53 → 55|39 → 40|0 → 0|

候选对数从 12892 增至 14611。新增正确匹配中，2 个来自新入围的来源，2 个来自原有候选的重新定位。 对照是原始 v0.16.0 的 footprint，新版是分组解码后的 shear。最小一档只找回 11/60。净增 4 个命中的双侧精确检验 p = 0.125，证据有限。缓存复扫和候选回放均逐对一致。这一轮限于花卉上的模拟编辑，不能直接推断真实拍摄的效果。沿用第 18 阶段的统计脚本和输出目录格式。

按[第 18 阶段](PHASE18.md)准备工作目录，使用 v0.19.5 运行新版。

```sh
export P="$B/p20"
mkdir -p "$P"
python -m research.phase20.prepare "$P" "$B"
PYTHONPATH="$V16" TRACE="$P/base.json" python -m research.phase18.observe "$P/test/images" --encoder footprint --out "$P/base"
TRACE="$P/new.json" python -m research.phase18.observe "$P/test/images" --encoder shear --out "$P/new" --cache-dir "$P/cache"
python -m dataleak.cli "$P/test/images" --encoder shear --out "$P/warm" --cache-dir "$P/cache"
python -m research.phase18.evaluate "$P" extreme
```
