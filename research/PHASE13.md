# 第 13 与 13.5 阶段 · 纯纹理干扰与真实场景复核

[纯纹理结果](results/phase13/verified.csv) · [逐对明细](results/phase13/pairs.csv) · [重采样](results/phase13/summary.json) · [真实场景](results/phase135/verified.csv)

## 纯纹理图库

针对大面积重复图案可能被错认成同一张图片的问题，图库只使用 DTD 纹理图片。1,000 张图库里有 120 张对应原图、880 张干扰图。查询有 120 张库内来源和 240 张库外来源，二者都接受相同的随机仿射或复合变换。每张源图只编辑一次。按来源 ID 排除历史查询，历史图库项可以在本阶段作为新查询的原图。因此这组考察新变换和图库条件，无法代表从未见过的图库。分别用已封存的 v0.9.5 robust 和 v0.12.0 consensus 运行完整扫描。全部输出用于主比较，两个版本的常规列表仅供估计人工复核取舍。

全部结果中，正确来源从 54 增至 71 / 120，误报从 0 增至 3 对，其中两张无来源查询受到影响。分层配对重采样的召回增幅 95% 区间为 7.50 至 21.67 个百分点。0.15%–0.5% 档从 12 增至 19 / 40，均无误报。两版常规列表各自找回 52、57 个来源，均无误报。新版新增的 3 对误报全部在额外核对组。仅看常规列表会漏掉 14 对正确匹配。

## 真实场景复查

沿用第 11 阶段的两组真实样本与第 11.5 阶段的独立截图，用已封存的 v0.12.0 再次完整扫描。这些是回归测试，没有新增真实查询。按原图 ID 计算所有输出，分别与当时实际执行的旧版对照。转传复用历史场景的不同平台路径。开发截图参与过规则设计。独立截图中的帖子不同，网站相同。

v0.12.0 的转传和翻拍组、开发截图组、独立截图组分别找回 299/304（误报 1 对）、98/98（误报 0 对）、41/42（误报 0 对）。

## 复现

B 为保留历史结果的工作目录，T、R 是两个新目录。OLD 和 V12 对应已解压的两个源码包内的 src 目录。前置数据见[第 11 阶段](PHASE11.md)、[第 11.5 阶段](PHASE115.md)、[第 12 阶段](PHASE12.md)。

```sh
export T="$B/p13" R="$B/p135"
mkdir -p "$T" "$R"
python -m research.phase13.prepare "$T" "$B"
PYTHONPATH="$OLD" python -m dataleak.cli "$T/test/images" --encoder robust --out "$T/robust"
PYTHONPATH="$V12" python -m dataleak.cli "$T/test/images" --encoder consensus --out "$T/consensus"
python -m research.phase13.evaluate "$T"
PYTHONPATH="$V12" python -m dataleak.cli "$B/p115/screens/images" --encoder consensus --out "$R/confirm"
for group in screens field; do
  PYTHONPATH="$V12" python -m dataleak.cli "$B/p11/$group/images" --encoder consensus --out "$R/$group"
done
python -m research.phase135.evaluate "$R"
```
