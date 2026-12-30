# 第 12.5 阶段 · 跨数据集复验

[逐组结果](results/phase125/verified.csv) · [组件消融](results/phase125/ablation.csv) · [逐对记录](results/phase125/pairs.csv) · [配对区间](results/phase125/summary.json)

第 12 阶段的局部评分器使用花卉和纹理数据训练。本次冻结参数，在 Oxford-IIIT Pet 压缩包顺序中跳过此前使用的前 800 个条目，取 240 个新的有效来源。图库共 1,500 张，包含 144 张对应原图、500 张历史宠物照片和 856 张其他干扰图。保留 96 次无来源查询。全部查询均为合成裁剪与复合变换，一半再经调色、拉伸和重压缩。宠物图像是真实照片，变换不等同于用户实际转发。训练与测试的数据域不同，旧版扫描器的一些组件曾在早期宠物数据上开发，不能称为整个系统从未见过该数据域。

|目标面积|有来源|v0.11.5|v0.12.0|
|---|---:|---:|---:|
|0.15%–0.5%|48|11|16|
|0.8%–2%|48|22|26|
|2%–5%|48|24|26|
|总计|144|57|68|

两版均无误报。新增 12 个正确来源，损失 1 个原有正确来源。召回率从 39.58% 升至 47.22%，查询配对重采样的增幅 95% 区间为 3.47 至 12.50 个百分点。复合组 34 → 39，二次压缩调色组 23 → 29，分母各 72。不能用 0/96 推断误报率为零。

固定对齐候选后，基础光度、加入排名、加入分块但去掉排名、完整模型分别找回 66、66、69 和 68 张，均无误报。去掉排名只多找回一张，证据不足以支持替换。两版均完整执行扫描器，v0.12.0 的逐对结果和分数与回放一致。

## 复现

先复现[第 12 阶段](PHASE12.md)，保留 B 下的历史工作目录。需使用 Oxford-IIIT Pet 的前 118,108,160 字节。若旧文件较短，先在新的工作目录准备完整前缀，保留已有文件。准备脚本会校验前缀并过滤重复项。V115 指向解压的 v0.11.5 的 src 目录。

```sh
export P="$B/p125"
mkdir -p "$P"
python -m research.phase125.prepare "$P" "$B"
PYTHONPATH="$V115" ALIGNMENTS="$P/checked.json" python -m research.phase115.observe "$P/test/images" --encoder precise --out "$P/ref"
python -m research.phase12.collect "$P"
python -m dataleak.cli "$P/test/images" --encoder consensus --out "$P/new"
python -m research.phase125.evaluate "$P"
```
