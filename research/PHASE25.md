# 第 25 与 25.5 阶段 · 检查同一原图里的竞争位置

[交互报告](../docs/localization.html) · [新场景分组](results/phase25/scenes/verified.csv) · [逐对误差](results/phase25/scenes/pairs.csv) · [配对区间](results/phase25/scenes/summary.json)

## 结论

用 v0.19.5 的 shear 对照 v0.25.5 的 native。位置正确要求来源正确且九点归一化投影误差的中位数不超过 0.10。错来源与同源错位互斥。每组图库 800 张，库外查询与库内查询等量。各组按裁剪像素实际面积分档，范围从 0.10% 到 0.20%，随后施加复合变换。所有查询均为模拟裁剪。

|数据|正确来源入围|正确来源|正确位置|错来源|同源错位|
|---|---:|---:|---:|---:|---:|
|[COCO 开发组](results/phase25/coco/verified.csv) / 240|127 → 157|72 → 117|67 → 115|0 → 0|5 → 2|
|[COCO 弱纹理压力组](results/phase25/stress/verified.csv) / 360|190 → 229|66 → 150|65 → 150|4 → 1|1 → 0|
|[新场景组](results/phase25/scenes/verified.csv) / 120|58 → 72|22 → 42|19 → 41|3 → 2|3 → 1|

开发组用于选择平移检查阈值。三组均实际运行 v0.19.5。开发组扫描到 v0.23.5，压力组扫描到 v0.24.5，在已有配对上回放后续过滤。新场景组实际运行 v0.25.5，逐对验证缓存复扫与过滤前记录重放。不同组来源、难度有别。

仅合计未参与平移规则选择的后两组，定位正确从 84/480 提升到 191/480，最小面积档从 20/160 提升到 53/160。错来源从 7 对降到 3 对，同源错位从 4 对降到 1 对。数据量不足以精确估计低误报率。新场景组单独的定位召回增量为 18.33 个百分点，配对重采样 95% 区间为 11.67 至 25.83 个百分点。最小面积档仅定位正确 7/40。优化首要瓶颈仍是正确来源入围。

## 新增检查的贡献

[平移核验](../src/dataleak/peak.py)在校正后的 192 × 192 区域，将查询中间 40 × 40 像素与各位置的亮度和高频细节同时对比。只有完整位于原图内的平移可作竞争位置。若距离预测中心至少 10 像素的同一个位置亮度相关性超过 0.98，且细节相关性超过中心 3 像素范围内最佳值减 0.02，拒绝该配对。仅作用于 tiny 分支。该步骤不会自动把候选替换为第二个位置。

相对于 v0.24.5，开发组少了 4 个同源错位，压力组少了 1 个错误来源，新场景组少了 2 个同源错位。三组均未丢失原先定位正确的配对。高重复场景仍可能损失真匹配。精确的九点误差仅在有生成变换的实验报告中可用。

## 新场景来源与复现

从第 17 阶段的原图中排除第 22 阶段用过的所有来源，检查像素摘要互斥。使用 114 个转传、60 个截图、66 个翻拍来源。每个来源至多尝试 80 次，要求实际面积落入指定档且中心亮度标准差至少为 1。一个翻拍来源未满足条件，换入同类后续来源。实际裁剪来源未曾参与这轮选参，原图片在历史实验中出现过。这项测试无法替代自然传播中的微小裁剪验证。

使用[第 24 阶段](PHASE24.md)工作目录、v0.25.5 环境与保留的 V195 源码目录。

```sh
P="$B/p255"
python -m research.phase255.prepare "$P" "$B"
PYTHONPATH="$V195" TRACE="$P/base.json" python -m research.phase21.observe "$P/test/images" --encoder shear --out "$P/base"
TRACE="$P/new.json" python -m research.phase24.record "$P/test/images" --encoder native --out "$P/new" --cache-dir "$P/cache"
python -m dataleak.cli "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/warm"
python -m research.phase25.evaluate "$B"
python -m research.phase235.examples "$P" scenes "$P/check.html"
python -m research.phase21.report
```

[多尺度候选消融](PHASE26.md) · [补查核验](PHASE27.md)
