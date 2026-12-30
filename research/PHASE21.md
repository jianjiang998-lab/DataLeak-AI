# 第 21 和 21.5 阶段 · 在原图上定位极小裁剪

[交互报告](../docs/localization.html) · [历史漏检](results/phase21/dev_geometry.csv) · [花卉](results/phase21/flowers/verified.csv) · [宠物](results/phase21/pets/verified.csv)

## 结果

从本地保留的 v0.19.5 源码包运行 shear。v0.21.0 的 native 在相同候选中重新定位未命中的查询。两组分别使用 800 张图库，保留面积均为原图的 0.10% 至 0.20%。查询和原图不在库内的干扰查询使用相同分布的变换。

|组别|有原图 / 无原图|正确来源入围|来源正确|位置也正确|错来源|同源错位|
|---|---:|---:|---:|---:|---:|---:|
|花卉|240 / 240|125|70 → 82|69 → 81|1 → 1|1 → 1|
|宠物|180 / 180|80|30 → 55|29 → 53|1 → 1|1 → 2|

两组分别有 20,668 和 16,223 对候选。脚本核对完整候选集合、旧匹配证据、每个新增来源及缓存复扫。花卉新增 12 个正确定位，配对召回增量的 95% 重采样区间为 2.50 至 7.92 个百分点。宠物新增 24 个正确定位，区间为 8.88 至 18.33 个百分点，另有一个新增配对找对来源却定位错误。未校正多次探索。最小子档 0.10% 至 0.13% 的正确定位分别为 11 → 15 / 80 和 4 → 9 / 60。两组错误来源数未下降。实际召回仍受限于候选缺失。

[花卉逐对结果](results/phase21/flowers/pairs.csv) · [花卉区间](results/phase21/flowers/summary.json) · [宠物逐对结果](results/phase21/pets/pairs.csv) · [宠物区间](results/phase21/pets/summary.json)

## 坐标与诊断

第 20 阶段的历史查询按原始随机种子重建，逐行核对包括像素摘要的清单和 v0.19.5 匹配证据。生成变换时保存半像素对齐的逆投影，单独存放在图片目录外。报告的归一化四边形将查询中的九个点映射到原图，再用真实变换投回查询。九点横纵坐标均取 0.2、0.5、0.8。距离的中位数不超过 0.10 记为位置正确。另附 0.05 阈值。该指标按归一化宽高计算，未直接评价反射填充区域。缺失误差用 999 标识。

历史最小档共 60 个有原图的查询。23 个未入围，11 个匹配，另有 26 个入围后漏报。按最后成功环节划分，13 个没有中心误差小于等于 0.30 的起点，8 个有近邻但未达到定位标准，1 个达到标准却未通过预筛，4 个在后续被拒绝。该组用于参数开发。

## 方法与消融

在五种分辨率上遍历 8 × 8 窗口。查询中心按四个角度、三种错切量重采样。亮度相关性加入均值颜色与对比度差异惩罚。对每张查询选至多 10 个已有候选来源，每个来源最多尝试 4 个分离的位置。用中心区域拟合仿射和受限透视校正，再评估外围环带、细节和归一化残差。对同一来源取最优位置，第一名与第二个不同来源的分数至少相差 0.16。最终分数下限 0.84，重复图案另有约束。补报均需人工确认。

在完整记录上重放每个来源只试一个位置时，花卉和宠物分别正确定位 80 和 51 张。取消来源分差及重复检查后，各组均多报一对错误来源。仅将分数下限改为 0.74 能额外找回一些样本，宠物的同源错位也增至 3 个。重放没有重新计时。只保留一个位置可能改变来源之间的竞争关系。

## 复现

用 [第 20 阶段](PHASE20.md)和[第 16 阶段](PHASE16.md)的工作目录。宠物组从归档前 255,000,000 字节中排除原有来源，使用 360 个新来源，620 张图库图片来自历史干扰项。花卉查询使用 480 个新来源，去重范围见准备脚本。历史图库可复用。均为程序模拟变换，不能代表自然截图与实拍的分布。V195 指向已解压的 v0.19.5/src，当前环境使用 v0.21.0。

```sh
python -m research.phase21.prepare "$B/p21" "$B"
python -m research.phase215.prepare "$B/p215" "$B"
PYTHONPATH="$V195" TRACE="$B/p21/dev.json" python -m research.phase21.observe "$B/p20/test/images" --encoder shear --out "$B/p21/dev"
python -m research.phase21.diagnose "$B/p21" dev
for P in "$B/p21" "$B/p215"; do
  PYTHONPATH="$V195" TRACE="$P/base.json" python -m research.phase21.observe "$P/test/images" --encoder shear --out "$P/base"
  TRACE="$P/new.json" python -m research.phase21.record "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/new"
  python -m dataleak.cli "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/warm"
done
python -m research.phase21.diagnose "$B/p21" base
python -m research.phase21.evaluate "$B/p21" flowers
python -m research.phase21.evaluate "$B/p215" pets
python -m research.phase21.report
```
