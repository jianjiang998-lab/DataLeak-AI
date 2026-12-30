# 第 14.5 阶段 · 按原图实际分辨率核验裁剪

[逐组对比](results/phase145/verified.csv) · [漏检去向](results/phase145/stages.csv) · [原图审计](results/phase145/audit.csv) · [逐对结果](results/phase145/pairs.csv) · [配对区间](results/phase145/intervals.json)

## 设计

保留 v0.12.0 的 consensus。通过 `--encoder footprint` 启用新模式，第一轮检索、两个排序列表及细窗口预算不变。对符合局部对齐条件的候选，按来源图像中投影四边形的面积开方估算边长。长边超过 1,024 像素的原图先缩小。将两边重采样为边长 32 至 96 像素的同尺寸图块。对每个通道归一化，对中心区域的 3 × 3 分块测量三种尺度的细节相关性、相对对比度和剩余偏差。新模型由 15 个局部特征与前序的 3 个评分组成，使用第 12 阶段记录的 1,810 个窗口拟合逻辑回归，222 个窗口对应正确来源。分数只用于排序和筛选。

同一来源的窗口先合并。新增项需达到 0.6，并领先不同来源至少 1.0，且两个尺度的细节都要通过下限。对原有补报中的可疑项复查细节。如果旧评分偏低且新证据也弱，检查其他位置是否同样高度匹配。避免把条纹图案的单个峰值当成唯一证据。新增匹配都进入额外核对组。精确副本及前序已经确定的整图匹配保持原有流程。

## 冻结对照

在旧纯纹理组、宠物组等历史记录上开发规则。新测试用 1,600 张图库及 576 个历史查询未使用过的来源，288 个有原图、288 个无原图，两个子集各有 192 个纹理来源和 96 个花卉来源。图库项有历史复用。六种面积和编辑组合在正负两边平衡。合成变换见准备脚本。观察器只记录窗口与对齐记录。第一轮中跳过定位的四个小窗口候选通过独立重复检索补齐，脚本核对候选总数和最终输出。

|目标面积|应找回|v0.12.0|v0.14.5|误报变化|
|---|---:|---:|---:|---:|
|0.15%–0.5%|96|31|34|1 → 1|
|0.8%–2%|96|54|54|3 → 2|
|2%–5%|96|56|57|1 → 1|
|总计|288|141|145|5 → 4|

两版同样检查 20,413 个候选对。231 个正确来源入围。旧版漏掉的 147 个来源中，57 个没有入围，16 个没有可用的局部窗口，15 个未得到初始对齐，32 个未进入细化核验，27 个在后续被拒绝。新版补回 4 个来源，旧版正确匹配全部保留。配对增量很小，双侧精确检验 p = 0.125。无法据此推断稳定提升。复扫时 576 个查询全部命中缓存，重复扫描无需编码，逐对证据与首次扫描一致。

开发组从 71/120 增至 76/120，误报从 3 减至 2。新组与开发组各有两对不同 ID 的原图具有大量几何一致的 SIFT 匹配。开发组这两对分别有 1,339 和 752 个内点，覆盖两侧较小的相对面积为 88.5% 和 91.2%。不合并标签，仍按编号计错。审计只在结果产生后读取完整来源，未把库外原图传给扫描器。转传与翻拍回归组的来源和路径沿用第 11 阶段。两版都找回 299/304，误报由 1 降为 0。这组已参与规则诊断，不能用作独立验证。

## 复现

B 为保留历史数据和中间文件的工作目录，V12 指向 v0.12.0 的 src。E 是新建目录。第 12 阶段和第 12.5 阶段的 checked.json 用于离线复算。使用 Apple MPS，依赖 local 和 research，可直接使用包内权重。

```sh
export E="$B/p145"
mkdir -p "$E"
python -m research.phase145.prepare "$E" "$B"
PYTHONPATH="$V12" TRACE="$E/dev.json" python -m research.phase145.observe "$B/p13/test/images" --encoder consensus --out "$E/dev"
PYTHONPATH="$V12" TRACE="$E/ref.json" python -m research.phase145.observe "$E/test/images" --encoder consensus --out "$E/ref"
python -m research.phase145.initial "$E"
python -m research.phase145.collect "$E" p12 p125 dev ref
python -m research.phase145.train "$E"
python -m research.phase145.audit "$B" --full
for name in new warm; do
  python -m dataleak.cli "$E/test/images" --encoder footprint --cache-dir "$E/cache" --out "$E/$name"
done
python -m dataleak.cli "$B/p13/test/images" --encoder footprint --out "$E/recheck"
python -m dataleak.cli "$B/p11/field/images" --encoder footprint --out "$E/field"
python -m research.phase145.evaluate "$E" --full
```

训练脚本在 E 中写出新权重，安装包使用内置的 footprint.json。跨版本复现时请用 v0.14.5 执行本阶段新模式的扫描。
