# 第 11.5 阶段 · 截图定位与学习式核验

[逐组指标](results/phase115/verified.csv) · [所有真值及误报对](results/phase115/pairs.csv) · [历史阈值扫描](results/phase115/fit.json) · [第 11 阶段](PHASE11.md)

使用 `--encoder precise` 启用。保留 v0.11.0 的 joint 作为对照，两种模式均执行完整命令行扫描。默认模式不变。

## 方法

1. 针对带有大面积纯色背景的查询，提取由背景包围的矩形连通域。对 16 × 16 灰度签名做检索，最多补充前 4 个相似候选，与已有嵌入照片和大范围投影匹配一起核对。以 128 × 128 的归一化照片检查灰度、带通细节、平均灰度误差和误差最大的三个分块。相似度高但局部偏差明显的竞争画面有可能被排除。保留精确匹配。此规则可能受水印、遮挡、边框和界面布局变化影响。
2. 在已有局部对齐流程之后，用 26 个光度特征和 4 个局部相似性或对比度特征训练逻辑回归。训练来自第 8.5 阶段开发集和第 9 阶段复合组，3,328 个窗口中 903 个为正例。同一对图片可贡献多个窗口，不能把窗口数当成独立样本量。验证使用历史第 8.5 阶段测试组的 904 个窗口。阈值曲线只用于开发，不代表扫描器结果。
3. 每个来源只保留最优窗口。要求学习分数至少为 0.5、领先其他来源至少 0.85、联合排序在前 3 且联合分数非负，并通过局部光度限制。只补充第一轮未解决项，随后继续细窗口回退。补充结果放入额外核对组，计入完整召回和误报。模型分数未经概率校准。

## 验证

独立裁剪组使用 2,000 张图库，240 个库内来源和 240 个库外来源。裁剪查询均未在第 11 阶段或更早的裁剪研究中使用。生成方法与第 11 阶段相同，随机种子、正负比例和图库规模不同。独立截图组使用另外 63 个帖子，42 个库内来源与 21 个库外来源。帖子不同，部分账号和网站界面沿用。两个截图组各使用 1,000 张图库。开发组的 147 张截图参与了背景检测及阈值设计。

|组别|正例|joint 找回|precise 找回|误报变化|
|---|---:|---:|---:|---:|
|新裁剪|240|103|108|3 → 3|
|新截图|42|41|41|0 → 0|
|开发截图|98|93|98|4 → 0|

新裁剪的 5 个补充匹配均为正确来源。新截图复扫复用全部 63 个查询，零张重新编码，结果及证据一致。开发截图的 4 对误报被消除，5 张漏检被补回。独立截图组两版持平，尚无证据表明误报率在其他平台普遍下降。

## 复现

按第 11 阶段准备工作目录 B。F 为新的工作目录，V11 指向 v0.11.0 源码包的 src。第 9 阶段的局部对齐中间记录用于训练。随包权重可直接用于推理。使用相同依赖重训，推理权重与重训参数的逐项输出一致性由评估脚本核对。

```sh
export F="$B/p115"
mkdir -p "$F"
python -m research.phase115.generate "$B" "$F"
python -m research.phase115.verify "$F"
python -m research.phase115.prepare "$F" "$B"
python -m research.phase115.real "$F" "$B" --fetch
PYTHONPATH="$V11" ALIGNMENTS="$F/checked.json" python -m research.phase115.observe "$F/test/images" --encoder joint --out "$F/joint"
python -m dataleak.cli "$F/test/images" --encoder precise --out "$F/precise"
PYTHONPATH="$V11" python -m dataleak.cli "$F/screens/images" --encoder joint --out "$F/screens11"
for suffix in 115 -warm; do
  python -m dataleak.cli "$F/screens/images" --encoder precise --cache-dir "$F/cache" --out "$F/screens$suffix"
done
python -m dataleak.cli "$B/p11/screens/images" --encoder precise --out "$F/development"
python -m research.phase115.evaluate "$F"
```

网页会变化，重新采集时请检查截图校验是否全部通过。数据、临时特征以及含原图缩略图的报告留在本地。
