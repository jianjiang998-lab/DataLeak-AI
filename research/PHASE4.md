# 第四阶段 · 真实照片、极端裁剪和复合编辑

[交互对照](../docs/generalization.html) · [主结果](results/phase4/scores.csv) · [分项](results/phase4/edits.csv) · [逐对记录](results/phase4/pairs.csv) · [漏检](results/phase4/misses.csv) · [几何证据](results/phase4/geometry.csv) · [阈值分析](results/phase4/sensitivity.csv)

在 7,138 张图片构成的混合图库中，保留 v0.3.5 再增加 SIFT 几何核对，多发现了 1,074 对真副本和 9 对误报。收益最大的是旋转压缩和模拟截图。最难的仍是只剩 5%–10% 面积的裁剪图，每 300 对只能找回 108 对。建议把新增配对交给人复核。

## 测量范围

- 从 [COCO](https://cocodataset.org/) 的[固定版本镜像](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d/data)读入两个验证分片，各 2,476 张。按解码、方向校正后的 RGB 字节检查重复。用种子 4051 打乱分配，3,000 张进入图库，1,952 张作为没有已知来源的查询。从图库的 1,800 张不同照片各生成一份副本。来源编号 coco_XXXX 是两个文件顺序拼接的行号。随机文件名和变换参数用种子 4050。
- [INRIA Copydays](https://lear.inrialpes.fr/~jegou/data.php.html#copydays) 提供 157 张图库照片和 229 张强变换查询，含打印扫描、模糊和涂改等。来源按文件名数字整除 100 分组。保留同一来源有多份副本这一情况。该组用于外部复核，未参与本轮阈值选择。这里与 COCO 混合检索，指标也采用图片对级别，不能与官方检索排名直接比较。
- 图库 3,157 张，查询 3,981 张，合计 12,568,017 个可能配对，其中 2,029 个同源。只有来源编号相同才计真阳性。编号不同的天然近重复会被计为误报。图库长边中位数 640 像素，范围 200–3,008。两个公开数据集可能与预训练图像有重叠。
- 所有检索、打分和去重均先于读取标签。标签仅供准备数据、评估和复核使用。旧版控制组从封存的 v0.3.5 源码运行，保留原权重、近邻、阈值、镜像和传统检查。归档 SHA-256 为 `76cee8bb5ebc5803ca8bfa6be4c02f5def5ae5c7eeee0b4540ef8ab3d988da5b`。

## 变换与找回数量

每张 COCO 副本随机裁剪后用双三次插值恢复原尺寸。分组依据是裁剪前后面积比例，宽高分别按比例开平方并四舍五入，边界有少量像素取整误差。四种复合变换均先保留约 20%–50% 面积。

| 查询类型 | 同源对 | v0.3.5 | SIFT | LightGlue | v0.4 | 旧版 + LightGlue |
|---|---:|---:|---:|---:|---:|---:|
| 保留 5%–10%，JPEG 95 | 300 | 5 | 105 | 119 | 108 | 121 |
| 保留 10%–20%，JPEG 95 | 300 | 57 | 197 | 215 | 206 | 222 |
| ±12°–35° 旋转，缩放 1.08，JPEG 30–60 | 300 | 44 | 276 | 281 | 277 | 283 |
| 四角偏移至多 12%，调色，JPEG 65 | 300 | 106 | 279 | 281 | 282 | 284 |
| 模拟截图边框、页眉及半透明水印，JPEG 55 | 300 | 32 | 275 | 288 | 276 | 288 |
| 水平翻转、高斯模糊，JPEG 50 | 300 | 189 | 270 | 275 | 286 | 289 |
| Copydays Strong | 229 | 106 | 168 | 175 | 178 | 182 |

COCO 中的复合编辑由程序生成，模拟截图没有经过真实屏幕和相机链路。外部样本也属于专门构造的复制检测基准。以上数据无法给出自然上传流量中的真实发生率。

## 检索和验证

1. v0.4 使用 v0.3.5 接受的全部配对与 SIFT 分支的并集。两个新匹配器使用同一批候选和描述符，独立分支都含 DINOv2 辅助检索。扫描器以 train、val、test 顺序两两比较，前一个集合为图库，后一个为查询。几何检索有方向性。
2. [几何分支](../src/dataleak/geometry.py)把灰度图等比缩至长边最多 512。OpenCV SIFT 检测响应点，去除重复中心，使用 RootSIFT 归一化。取最多 192 个点，按实际数量向下取整至 192、160、128、96、64、48、32、24、16 或 8，少于 8 个跳过。为查询图另提取镜像特征。
3. 仅从图库取两组各 8,192 个描述符作词典，种子 404。两次最近词分配、二值词频、图库逆文档频率和 L2 归一化后，保留原方向两个近邻、镜像一个近邻，再补一个 DINOv2 全图近邻。共 13,769 个不同图片对，含镜像共 14,797 次核对。1,830 个同源对进入候选。词袋和 DINOv2 的单独覆盖见 edits.csv 中的 bow 和 dino。
4. SIFT 使用双向最近邻和图库侧 0.8 比率检验。[LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73) 使用官方 SIFT 权重，共九层，关闭提前退出、点剪枝和 FlashAttention，按点数分批，每批最多 12 对。未训练新权重。
5. 两者均用单应矩阵和 RANSAC，重投影阈值 3 像素，最多 1,000 次，置信参数 0.995。至少 8 个内点，内点比例至少 35%，两幅图的内点凸包面积分别至少占 0.3%。同一配对任一方向通过即可。主规则在查看评估结果前写入。光滑区域、重复纹理和非平面形变可能造成漏检或误报。

## 选择与局限

| 方案 | 找回 | 误报 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|
| v0.3.5 | 539 | 30 | 94.73% | 26.56% | 41.49% |
| SIFT | 1,570 | 16 | 98.99% | 77.38% | 86.86% |
| LightGlue | 1,634 | 269 | 85.86% | 80.53% | 83.11% |
| v0.4 · 旧版 + SIFT | 1,613 | 39 | 97.64% | 79.50% | 87.64% |
| 旧版 + LightGlue | 1,669 | 290 | 85.20% | 82.26% | 83.70% |

在这批数据和固定规则下，v0.4 的 F1 最高，单独 SIFT 的误报最少。v0.4 的 39 对误报中，29 张无已知来源的查询被标记，占 1,952 张的 1.49%。两者分母不同。基于固定图库，按查询来源聚类进行 2,000 次成对重采样，种子 4052。同一原图的多个查询一起抽取。v0.4 相对 v0.3.5 的 F1 增幅为 46.15 个百分点，[95% 百分位区间](results/phase4/intervals.csv)为 43.86 至 48.35 个百分点。区间未涵盖更换图库、阈值选择和不同部署分布。

**阈值敏感性。** 事后只把最少内点从 8 提到 12，LightGlue 分支的误报由 269 降至 35，找回由 1,634 降至 1,551。共同阈值并不代表两个匹配器各自最优。该扫描只作诊断，未反向调整主结果。采用不同参数前需要单独的开发集和新测试集。

**下一步。** 416 对漏检中有 193 对未入几何分支候选，223 对进入后没通过。只保留 5%–10% 的一组分别占 101 和 91 对。优先在新的来源上验证分块检索和更高的关键点预算。没有理由仅靠下调内点数解决全部问题。

## 在 Mac 上复现

完整扫描仅需安装项目的 local 依赖。以下为研究环境，从项目根目录使用 Python 3.12 全新虚拟环境，准备新的 data/p4 和 reports/p4 目录。LightGlue 只用于对比，避免再引入一套非 headless 的 OpenCV。下载后的文件由准备和匹配脚本检查 SHA-256。

```sh
python -m pip install -c research/local-constraints.txt ".[local,benchmark,research,test]"
python -m pip install kornia==0.10.0 kornia-rs==0.2.1
python -m pip install --no-deps "https://github.com/cvg/LightGlue/archive/5a650c444718caffc2669dc0094cde908f42dd73.zip"
python -c 'from dataleak.embeddings import weights,MODELS; [weights(k,".models",True) for k in MODELS]'
export TORCH_HOME="$PWD/data/p4/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
curl -fL https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth -o "$TORCH_HOME/hub/checkpoints/sift_lightglue_v0-1_arxiv.pth"
for k in original strong; do
  curl -fL "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_${k}.tar.gz" -o "data/p4/$k.tgz"
done
for f in val-00000-of-00002-c4f2e391ee4aba11.parquet val-00001-of-00002-7af5414a3b178949.parquet; do
  curl -fL "https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/$f" -o "data/p4/$f"
done
python research/phase4/prepare.py data/p4 data/p4/images
python research/phase4/control.py data/p4/images data/p4/base --device mps
python research/phase4/keypoints.py data/p4/images data/p4/kp
python research/phase4/retrieve.py data/p4/kp --base data/p4/base --device mps
python research/phase4/match.py data/p4/kp sift
python research/phase4/match.py data/p4/kp lightglue --device mps
python research/phase4/evaluate.py data/p4/images data/p4/base data/p4/kp reports/p4
python research/phase4/report.py reports/p4 reports/p4/comparison.html
python research/phase4/report.py reports/p4 ../private-review.html --images data/p4/images
python -m pytest -q
```

可在运行 control.py 时将 PYTHONPATH 指向解压后的 v0.3.5/src。随 v0.4 提供的 local 模式保留相同逻辑。只复现无图看板可运行 `python research/phase4/report.py research/results/phase4 docs/generalization.html`。带图报告只保存在项目之外。不要重新分发第三方照片、模型和特征缓存。

**本机记录。** Apple M5，16 GiB，神经网络及词分配用 MPS，SIFT 和几何估计用 CPU。[日志汇总](results/phase4/run.json)中对照 504.24 秒，RootSIFT 提取 305.62 秒，建词和检索约 39.61 秒，两个匹配器分别 45.90 和 179.15 秒。部分任务并发运行，时间不代表串行扫描总耗时。全量重放使用缓存的关键点、全局向量和旧版结果，重新计算候选与几何验证，1,652 对全部一致。另用 Mac 启动器端到端扫描 162 张，保留旧版 49 对并新增 26 对。小图库近邻和词典会变化，此项只验证集成。不同设备可能出现阈值附近的浮点差异。
