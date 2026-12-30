# 3.5 阶段 · 大幅裁剪后的图片查重

[交互报告](../docs/local.html) · [汇总表](results/phase35/scores.csv) · [分项表现](results/phase35/edits.csv) · [新增定位框](results/phase35/alignment.csv) · [漏检诊断](results/phase35/misses.csv)

**结论**　用 v0.3 先找候选，再把疑似裁剪图放回原图中定位，能找回大多数被全图比对漏掉的裁剪副本。新测试中，单独使用局部灰度和细节相关性已经能达到完整版的命中与误报数。DINOv2 空间特征的额外收益仍需验证。

## 对照和数据划分

保留 [v0.3 分类器](../src/dataleak/fusion.json)、检索代码、阈值和传统查重结果。每组的对照与局部模式共用同一批图像和候选。复跑的旧组命中与误报总数均与[三阶段记录](results/phase3/scores.csv)一致。只有 CIFAR-10 dev 和新 pilot 用于选择局部阈值。旧 stress 组的弱项已知，复测仅衡量回归表现。独立评估以新 fresh 组为主。

沿用[上阶段](FUSION.md)的 [STL-10](https://cs.stanford.edu/~acoates/stl10/) 测试集与顺序。按种子 2026 打乱，按解码后的 RGB 字节去重。前 5,600 张属于旧组。随后 600 张给 pilot，另 1,700 张给 fresh。各组原图编号无交叉，不能排除同一场景的近重复照片或预训练数据重合。

| 组别 | 图库 | 人工生成副本 | 无对应原图的查询 | 文件总数 | 生成种子 |
|---|---:|---:|---:|---:|---:|
| pilot | 400 | 300 | 200 | 900 | 3551 |
| fresh | 1,200 | 1,000 | 500 | 2,700 | 3552 |

每个被选中的原图生成一份副本。96×96 图像的方形裁剪边长在原边长的 42% 至 65% 之间均匀采样并取整，保留约 18% 至 42% 的面积。矩形长边为 67% 至 90%，横竖随机。位置随机，双三次插值恢复至 96×96。镜像为水平翻转，JPEG 质量在 32 到 70 之间取整数。每种编辑等量生成。文件名随机，标签与真实裁剪框只在评估时使用。

## 匹配算法

1. 对 DINOv2、CLIP 和灰度结构分别取双向前八近邻并合并。保留 v0.3 已通过的所有配对，只对其余候选运行[局部匹配](../src/dataleak/local.py)。两张图都可作为原图，允许水平镜像。
2. 在 16×16 灰度图上搜索 20 种方形或矩形窗口。保留最佳归一化相关系数至少 0.80 的位置。在 48×48、96×96 两级利用 [OpenCV 模板匹配](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html)细化位置和尺寸。第一级至少 0.72，目标和裁剪区域的灰度标准差至少 4。
3. 将定位区域放大后计算灰度相关系数和高频细节相关系数。高频图由灰度图减去高斯模糊图得到，σ 为 1.6。要求灰度相关至少 0.97，细节相关至少 0.80。细节在 0.55 至 0.80 之间时，额外要求空间特征平均余弦相似度至少 0.35。
4. 复用冻结的 [DINOv2](https://arxiv.org/abs/2304.07193) ViT-S/14 同一轮前向计算。将 16×16 的空间特征按 2×2 平均池化，减去本图空间均值并归一化，以半精度保存 8×8×384 个数值。根据预测框和镜像方向，用双线性插值对齐中心 6×6 个位置。整个实验未重新训练编码器或 v0.3 分类器。

报告里的框用 96×96 坐标系下的左上角、宽和高表示。绿色框只出现在局部新增配对。相关系数不能直接解释为泄漏概率。命令行的余弦阈值不调整融合或局部判定，传统查重的镜像开关仅影响传统步骤。

## 结果与消融

| fresh 编辑 | v0.3 找回 | v0.3.5 找回 | 召回率变化 |
|---|---:|---:|---:|
| 大幅方形裁剪 | 55/250 | 238/250 | 22.0% → 95.2% |
| 裁剪后 JPEG 压缩 | 55/250 | 233/250 | 22.0% → 93.2% |
| 裁剪后镜像 | 38/250 | 239/250 | 15.2% → 95.6% |
| 矩形裁剪 | 159/250 | 226/250 | 63.6% → 90.4% |
| 总计 | 307/1,000 | 936/1,000 | 30.7% → 93.6% |

| fresh 方案 | 找回 | 误报 | 精确率 | F1 |
|---|---:|---:|---:|---:|
| v0.3 | 307 | 30 | 91.10% | 45.92% |
| 加局部定位，细节至少 0.80 | 920 | 32 | 96.64% | 94.26% |
| 加局部定位，细节至少 0.55 | 936 | 33 | 96.59% | 95.07% |
| v0.3.5，边界样本再核对空间特征 | 936 | 33 | 96.59% | 95.07% |

F1 增加 49.15 个百分点。[配对重采样](results/phase35/paired_deltas.csv)的 95% 区间为 45.94 至 52.40 个百分点。固定图库、排序和模型，按查询有放回抽样 2,000 次，种子 3553。该区间不涵盖换图库或重新调参带来的变化。

旧 stress 组的大幅裁剪从 21/100 提升到 97/100。整组从 653/800 提升到 778/800，误报维持 56。STL-10 常规组从 770 增至 799，误报维持 48。CIFAR-10 测试组从 707 增至 775，误报从 38 增至 39。与宽松细节方案相比，空间特征在 stress 减少 1 对误报，在 pilot 减少 2 对误报，在 CIFAR-10 测试组少找回 2 对。暂时不能断言加上空间特征总是更好。

## 复核发现

- 新增 629 对真副本中，626 对的预测框与真实框交并比至少 0.90。此分母只包含新增真阳性。原版直接命中的配对没有预测框。
- 64 对漏检中，2 对未检索到，8 对未通过粗定位，1 对未通过定位细化，53 对未达到灰度相关阈值。后者中有 23 对的框交并比已达到 0.90。下一轮可在新数据上测试多候选框、亚像素对齐和对压缩更稳健的细节比对。
- [误报记录](results/phase35/errors.csv)按来源编号严格计分。新增 3 对中有两对涉及编号 2418 与 2464 的相似猫图，另一对涉及 5818 与 6335 的灵长类照片。保留原始计分，建议人工核对。报告不会删除原图。
- 此结论限于小图和程序生成的编辑。任意角度旋转、透视、极小区域、多份副本、真实高分辨率照片和大规模图库仍需独立验证。全图相似度矩阵的内存随两边图片数的乘积增长。

## 成本与复现

Apple M5，16 GiB。MPS 运行两个编码器，CPU 做几何定位。Mac 启动器完整扫描 fresh 用时 114.13 秒，其中局部阶段核对 44,387 对候选用时 29.46 秒。共输出 969 对，跳过 0 张，所有配对与 632 个新增定位框均与离线评估一致。单次计时包含启动和报告生成，不作为设备间性能对比。[缓存实验计时](results/phase35/timing.csv)只计离线评估中的对应步骤。

在项目根目录使用 Python 3.12。先安装依赖，再按 [FUSION.md](FUSION.md#local-cost-and-replication) 中的下载和准备命令取得两个权重、两个 parquet 文件并运行 prepare_fusion.py，生成 data/phase3。无需重新拟合分类器。已有缓存可直接复用，以下输出目录请使用新路径。

```sh
python -m pip install -c research/local-constraints.txt ".[local,benchmark,research,test]"
# 准备好上述输入后继续
python research/patch_cache.py --features data/phase3 --out data/patches --device mps
python research/crop_challenge.py --stl data/stl10.parquet --out data/crops --device mps
python research/local_study.py --features data/phase3 --patches data/patches --out data/local_scores dev stress external test
python research/local_study.py --features data/crops --patches data/crops --out data/local_scores pilot fresh
python research/evaluate_local.py --old data/phase3 --new data/crops --cache data/local_scores --out reports/local
python research/report_local.py reports/local reports/comparison.html
dataleak data/crops/fresh --encoder local --device mps --out reports/crops
python -m pytest -q
```

只想查看已有实验时，直接打开 docs/local.html，或运行 `python research/report_local.py` 从随项目提供的 CSV 重新生成页面。跨平台浮点差异可能影响阈值附近的结果。数据、权重、特征和含缩略图的复核报告均只留在本机。
