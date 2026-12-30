# 第 9 阶段 · 复合裁剪、色偏与同场景误报

[交互对照](../docs/robust.html) · [候选](results/phase9/retrieval.csv) · [逐对记录](results/phase9/pairs.csv) · [核验与消融](results/phase9/verified.csv) · [训练记录](results/phase9/fit.json)

## 运行方式

```sh
python -m pip install ".[local]"
dataleak /path/to/dataset --encoder robust --download --out reports/robust
dataleak /path/to/dataset --encoder micro --out reports/micro
```

在 Mac 启动器中选择「实验 · 复合裁剪与色偏检索」。完整原图应放在 train，裁剪查询应放在 test。已有 DINOv2 权重时可省略下载开关，新描述器随包提供。`--cache-dir` 仍需设在图片目录之外。报告含来源路径和局部预览，应按原始图片的敏感程度保管。

## 新测试集

固定沿用原 10,000 张图库，排除所有此前使用过的查询来源，重新抽取 Flowers 102 和 DTD 各 312 张查询。每个来源只出现一次。有来源 480 张，无来源 144 张，两类都按相同分布编辑。对所有图片施加随机仿射、透视、固定偏色和三次 JPEG 压缩。半数图片在压缩后反向补偿固定色偏，再随机改变通道增益、伽马与亮度，缩放到高 300 像素、宽高比约 0.81–1.21 并再次压缩。两种编辑互相独立抽图，不能按两组之间的差值估计某一种编辑的因果影响。

|查询|正例|v0.8.5 找回|v0.9 找回|两版误报|
|---|---:|---:|---:|---:|
|复合变换|240|62|93|1 / 1|
|额外偏色与变形|240|54|77|4 / 4|
|总计|480|116|170|5 / 5|

召回率 24.17% → 35.42%，精确率 95.87% → 97.14%。按有来源和无来源的查询分层，3,000 次配对 bootstrap 给出的召回率增量 95% 区间为 +8.54 至 +13.96 个百分点。两版均有 3 / 144 个无来源查询出现误报。仍有 310 个真实来源未找回，不能据此断言某个数据集中不存在图片泄漏。[区间](results/phase9/intervals.json)

## 方法与消融

1. 保留 v0.8.5 的全部通道。对第一轮没有匹配的查询补查，避免把第二个描述器返回的近邻直接当成泄漏。
2. 新网络学习局部窗口在颜色和几何变化下的相似度。输入仍为 4×4 RGB，按通道去均值并按各自对比度归一化，整体方差约束减少平坦色块的噪声放大。网络为 48 → 128 → 64，GELU 激活、L2 归一化，共 14,528 个参数。沿用独立的 300 张 COCO 训练图和 60 张验证图。96,000 对训练窗口扩大通道增益和几何扰动，双向对比损失加入批内最相似负样本的间隔损失。30 轮中选择验证集前 8 命中最高的第 26 轮。1,600 个验证查询对应 19,200 个窗口，未经网络的前 8 命中率为 57.31%，网络为 67.19%。本轮扰动比上一轮更强，不能跨轮直接比较这两个验证集。
3. 在归一化坐标下采用 0°、±15°、±30° 和 1.28 倍中心放大，覆盖 7 个窗口尺度。对每个来源保留最优位置，取前 12 张图库图片。仿射与单应性校正后，要求细节相关性至少 0.97、对比度归一化的颜色残差低于 0.15，并沿用原有绝对残差和候选竞争检查。
4. 全幅场景只在同一查询存在高相关、投影与参考边界几乎重合的来源时，才过滤明显错位且分数更弱的竞争图。精确重复和截图匹配继续保留。真实的多来源也可能被过滤，建议用 micro 同时复核重要数据。

|配置|核验通过的正确来源|误报对数|
|---|---:|---:|
|v0.8.5|116|5|
|新描述器，沿用较宽松的补查阈值|173|7|
|新阈值，前 8 张|164|5|
|新阈值，前 12 张|170|5|
|只看常规列表|163|3|

把所有查询交给两个单独的检索通道，均只取前 8 张时，旧微区通道找到 145/480，新通道找到 214/480。两者同时改变了窗口、角度、归一化和网络。完整方法的候选并集从 13,782 对增至 19,390 对，包含的正确来源从 255 增至 335。未匹配的图片越多，补查成本越高。

## 原测试集复测

复用第 8.5 阶段的完整命令行报告，追加第二轮检索。[原测试集复测](results/phase9/regression.csv)与[第 8.5 阶段记录](results/phase85/verified.csv)使用相同查询。该组结果用于检查回归，本阶段新增的复合裁剪是独立评估。面积按生成时目标范围分组，取整后可能略微超出边界。

|保留面积|v0.8|v0.8.5|v0.9|
|---|---:|---:|---:|
|0.25%–0.75%|11 / 160|63 / 160|77 / 160|
|0.8%–2%|53 / 160|74 / 160|94 / 160|
|2%–5%|96 / 160|105 / 160|118 / 160|
|合计|160 / 480|242 / 480|289 / 480|
|误报对数|11|5|5|

## 翻拍与独立扫描

第 8.5 阶段的转传与翻拍复验组已用于本轮诊断，因此归入开发数据。两版都找回 98/108，错报从 2 对减少到 1 对。剩余错报与 UHDM 的 0209、0239 两个编号有关，跨来源局部匹配的最低相关分值高于同来源参考图，保守规则没有将其过滤。

另从 UHDM 的 0284–0427 采集 144 张新翻拍，96 张有参考图，48 张留出来源，加入 904 张其他干扰。两版各找回 81/96，均无误报，漏检 15 张。这个独立组无法证明新方法降低了真实误报。[真实样本统计](results/phase9/real.csv) · [逐对核对](results/phase9/real_pairs.csv)

两版分别扫描 10,624 张图片，没有跳过文件。v0.8.5 用时 427.75 秒，v0.9 用时 611.73 秒。两份完整报告各自与离线评估的匹配对完全一致。并发实验及内存压力会影响本次耗时，时间只作为实际运行记录。新翻拍组复扫复用全部 144 张查询，未重新编码，逐对证据一致。[命令行核对](results/phase9/cli.csv)

## 复现

先完成[第 8.5 阶段](PHASE85.md)，保留未改动的 `p85` 目录及其完整报告。新权重已随包提供，训练脚本会另外将参数存入工作目录。扫描固定使用包内权重。若要试用重训权重，可在独立项目副本内替换 `src/dataleak/chroma.npz` 并重新安装。第 8.5 阶段源码归档的 SHA-256 是 `06fabbc8929c786a0ae2bdd86bcd1b3bc372562978ec981dca44e48e695fe51d`。

```sh
export B=/path/to/work
export D="$B/p9"
export OLD=/path/to/unpacked/DataLeak-AI-v0.8.5/src
mkdir -p "$D"
python -m research.phase9.prepare "$D" "$B"
python -m research.phase9.train "$B/p5" "$D"
python -m research.phase9.control "$D" "$B/p6"
python -m research.phase9.find "$D" "$B"
python -m research.phase9.evaluate "$D" "$B"
python -m research.phase9.regression "$D" "$B"
python -m research.phase65.full "$D/test" "$B/p6" "$D/full"
PYTHONPATH="$OLD" /usr/bin/time -l python -m dataleak.cli "$D/full" --encoder micro --out "$D/full85" > "$D/full85.log" 2>&1
/usr/bin/time -l python -m dataleak.cli "$D/full" --encoder robust --out "$D/full90" > "$D/full90.log" 2>&1
python -m research.phase9.reconcile "$D" "$B/p6"
python -m research.phase9.real "$D" "$B"
python -m dataleak.cli "$B/p85/confirm/images" --encoder robust --out "$D/confirm90"
PYTHONPATH="$OLD" python -m dataleak.cli "$D/validation/images" --encoder micro --out "$D/validation85"
python -m dataleak.cli "$D/validation/images" --encoder robust --cache-dir "$D/cache" --out "$D/validation90"
python -m dataleak.cli "$D/validation/images" --encoder robust --cache-dir "$D/cache" --out "$D/validation90-warm"
python -m research.phase9.evaluate "$D" "$B" --real
python -m research.phase9.report
```

训练与评估用图片均保存在工作目录。下载的翻拍归档分段保存在 `p85`，会按每段 SHA-256 和每个条目 CRC 进行检查。归档没有随代码公开。时间采集命令针对 macOS，运行其他平台时应调整计时方式。未指定设备的研究脚本默认使用 MPS，换成 CPU 时可在特征提取和搜索步骤传入 `--device cpu`。
