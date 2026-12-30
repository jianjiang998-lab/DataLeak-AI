# 15.5 · 低对比度补报的代价

从第 15 阶段的一对误报中选取细节相关度下限 0.18，冻结后换用 720 个新来源。图库含 1,200 张图片，360 张查询有对应原图，另 360 张没有。每个裁剪区间各有 120 张正样本。花卉与纹理来自公开图片，变换由程序生成。前两轮的查询来源已排除，图库可以复用。

|判定|正确匹配|保留 0.15% 至 0.5% 面积|误报对|
|---|---:|---:|---:|
|v0.14.5|209|54|4|
|v0.15.0 规则回放|219|63|4|
|v0.15.5|216|60|4|

在同一批原始对齐记录上重放两个补报条件。严格版另做完整扫描，返回的每一对都与重放一致，旧证据原样保留。缓存复扫复用 720 个查询。严格版比原始版多找回 7 张，配对重采样 95% 区间为 0.56 至 3.61 个百分点。与宽松版相比，严格版损失 3 个极小裁剪，未减少误报。因此只保留严格版供研究对照。误报对数相同不能证明两者的总体误报率相同。

[分层指标](results/phase155/verified.csv) · [逐对结果](results/phase155/pairs.csv)

按[上一阶段](PHASE15.md)准备数据。V145 指向旧版 src，新扫描使用 v0.15.5。

```sh
export P="$B/p155"
python -m research.phase155.prepare "$P" "$B"
PYTHONPATH="$V145" TRACE="$P/base.json" python -m research.phase145.observe "$P/test/images" --encoder footprint --out "$P/base"
for name in new warm; do
  python -m dataleak.cli "$P/test/images" --encoder footprint --cache-dir "$P/cache" --out "$P/$name"
done
python -m research.phase155.evaluate "$P" --full
```
