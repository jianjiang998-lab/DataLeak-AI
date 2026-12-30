# 17 · 更大的真实场景回归组

[分组统计](results/phase17/verified.csv) · [逐对记录](results/phase17/pairs.csv) · [配对区间](results/phase17/summary.json) · [新增截图清单](phase17/screens.json)

在同一份 2,000 张图库和 1,189 张查询上分别完整运行 v0.9.5 的 robust 和 v0.16.0 的 footprint。沿用第 8.5、11、11.5 阶段的转传、屏幕翻拍及网页截图，合并跨平台同源编号，去掉 120 条重复查询，再加入 43 张此前未纳入评测的截图。图库还包括花卉和纹理干扰图片。统计所有配对，包括额外核对组。

|场景|有原图|无原图|正确匹配|误报对|
|---|---:|---:|---:|---:|
|转传|334|174|334 → 334|2 → 2|
|翻拍|190|142|172 → 172|1 → 0|
|历史截图|204|102|186 → 203|4 → 0|
|新增截图|28|15|28 → 28|0 → 0|
|合计|756|433|720 → 737|7 → 2|

召回率从 95.24% 增至 97.49%。原图不在库内却触发误报的查询数从 2 降至 1。其余错误涉及有对应原图的查询。历史截图新增 18 个命中，也丢失了 1 个旧命中，净增 17 个。复扫复用 1,189 个查询，全部证据与首次扫描一致，历史素材参与过开发。新增截图沿用同一网站，截图内图片与原图的中心相关度要求超过 0.90。这 43 张不能代表遮挡严重、其他平台或手机实拍场景。两版在新增截图上持平，未证明对新场景的优势。仍有 18 张翻拍没有找回。

按历史阶段准备本地素材，包括新增清单中的截图和位置记录。实验目录使用新路径，V95 和 V16 指向对应解压版的 src。原图、截图和生成的图片报告不放入源码包。

```sh
export P="$B/p17"
mkdir -p "$P"
python -m research.phase17.prepare "$P" "$B"
PYTHONPATH="$V95" python -m dataleak.cli "$P/test/images" --encoder robust --out "$P/base"
for name in new warm; do
  PYTHONPATH="$V16" python -m dataleak.cli "$P/test/images" --encoder footprint --out "$P/$name" --cache-dir "$P/cache"
done
python -m research.phase17.evaluate "$P"
```
