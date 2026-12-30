# 16 和 16.5 · 多角度重试能找回哪些裁剪

[交互对比](../docs/scale.html) · [宠物逐对记录](results/phase16/pets/pairs.csv) · [花卉逐对记录](results/phase16/flowers/pairs.csv)

在 14.5 阶段的历史样本上选择参数。两次新测试都用相同的 v0.15.0 作为对照。v0.16.0 沿用它的低对比度判定，未采用第 15.5 阶段的严格条件。只对尚未匹配的查询，轮流从微区、颜色、细网格中选最多 12 个已有窗口。每个窗口尝试原角度及左右各 12 度、三种缩放，先对比中心灰度和高频成分，再用 ECC 精调仿射变换。用已有局部核验模型重新评分。同一来源只保留最高分，来源之间分差小于 0.85 时不补报。所有新增项均标为额外核对。

|测试组|候选对|正确来源入围|原有命中|每路仅第 1 个|每路前 2 个|完整重试|两版误报|
|---|---:|---:|---:|---:|---:|---:|---:|
|宠物|22,025|228/300|146|152|152|153|1|
|花卉|16,167|207/240|147|150|151|151|6|

宠物组保留面积 0.15% 至 0.5% 时从 26 增至 30 / 100，花卉从 32 增至 35 / 80。两组均保留旧结果、证据和候选数。重放对照版的窗口得到与新版扫描相同的补报。两组缓存复扫合计复用 1,080 个查询，零张重新编码。减少重试次数的结果由窗口记录重放，未独立计时。

宠物组配对召回增量 95% 重采样区间为 0.67 至 4.00 个百分点，双侧精确检验 p = 0.015625。花卉为 0.42 至 3.33 个百分点，p = 0.125。小样本重采样只覆盖实际观测到的增减，单向变化时可能过于乐观。未校正跨阶段多重比较。两次误报都没有增加，不能据此推断真实误报率下降。

## 数据与复现

宠物组图库 1,000 张，包括 400 张旧干扰图。另取 900 个新来源，300 张有对应原图的查询、300 张无对应原图的查询和 300 张干扰图。花卉组图库 1,200 张，480 张查询，两类各半。排除过往查询来源，图库干扰项允许复用。两组都使用程序模拟复合编辑。每组一半查询追加偏色、拉伸和压缩。面积分档基于变换前的目标比例，实际裁剪受像素取整影响。

按[第 15.5 阶段](PHASE155.md)和[第 12.5 阶段](PHASE125.md)准备历史数据。将 [Oxford-IIIT Pet 图片归档](https://thor.robots.ox.ac.uk/pets/images.tar.gz) 保存为工作目录 p16/data.bin，脚本校验前 255,000,000 字节。V15 指向解压后的 v0.15.0/src。新版使用 v0.16.0。下列命令在 Mac 的 MPS 上运行。

```sh
mkdir -p "$B/p16" "$B/p165"
python -m research.phase16.prepare "$B/p16" "$B"
python -m research.phase16.flowers "$B/p165" "$B"
for P in "$B/p16" "$B/p165"; do
  PYTHONPATH="$V15" TRACE="$P/base.json" python -m research.phase145.observe "$P/test/images" --encoder footprint --out "$P/base"
  for name in new warm; do
    python -m dataleak.cli "$P/test/images" --encoder footprint --cache-dir "$P/cache" --out "$P/$name"
  done
done
python -m research.phase16.evaluate "$B/p16" --replay
python -m research.phase16.evaluate "$B/p16"
python -m research.phase16.evaluate "$B/p165" --flowers --replay
python -m research.phase16.evaluate "$B/p165" --flowers
python -m research.phase16.report
```
