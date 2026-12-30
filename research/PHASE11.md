# 第 11 阶段 · 极端裁剪的候选召回与端到端验证

[交互对照](../docs/joint.html) · [候选集合](results/phase11/retrieval.csv) · [等额排序](results/phase11/top8.csv) · [最终结果](results/phase11/verified.csv) · [真实样本](results/phase11/real.csv) · [逐对明细](results/phase11/pairs.csv) · [区间](results/phase11/intervals.json)

## 对照和计数

从 v0.9.5 源码包单独运行 robust，保留旧权重、旧代码、原始扫描报告。对相同目录运行 v0.11.0 的 joint，两者均调用真实命令行入口，读取图片并生成报告。候选观察器只记录扫描产生的索引与分数，不加载答案。对照另运行一次无观察器的命令，评估脚本核对两次配对和证据、每张图片路径、跳过项以及候选总数。不同来源 ID 之间的匹配一律记作误报，即使视觉上很相似。额外核对组也算入输出。命中以图库原图与查询构成的一对为单位。

固定第 6 阶段的 10,000 张图库。新查询来自 Flowers102 与 DTD，各有 240 张带库内原图、72 张来自库外。每个来源只编辑一次，未复用历史查询的来源，图库及部分历史干扰项会复用。每档目标裁剪面积包含 160 张有来源和 48 张无来源的查询。实际面积受整数像素取整影响。两种变换均有旋转、剪切、透视扰动、颜色变化及三次 JPEG 压缩，第二种额外施加随机伽马、通道增益、宽高比变化与再次压缩。极端裁剪属于合成压力测试。

## 联合排序网络

复用[第 10 阶段](PHASE10.md)开发数据的 37,843 个候选对，其中 391 个正确。网络输入为六通道排名、两种局部得分与三个几何一致性特征。训练折内标准化并截断到 ±6，经过 32、12 个 ReLU 隐藏单元后输出一个分数。AdamW 训练 16 轮，正例权重 6。每折按查询分组并按类型、面积和库内外分层。五折前 8 命中数分别为线性 362、神经网络 371、两者均分 369，分母为 480。部署使用完整开发集训练，与第 10 阶段 28 维线性模型等权合并原始分数。用历史复合组的 38,128 对数据逐项核对离线与在线的全部 31 个输入。

第一轮后，对仍未解决的查询取微区和色偏描述器各前 32 的并集。联合前 12 名在两个窗口位置分别核验，同时保留单通道前 8 和前 12 名。前 3 且联合分数至少为 −1 的候选可使用较宽的核验阈值，仍须通过局部残差、细节及竞争者检查。最后仅为未解决项追加六个网格、三个方向的细窗口，取前 8 名。对于已有高置信全幅匹配的查询，检查错位竞争图的重叠率，避免将相邻视角当成副本。这种规则可能抑制实际存在的多来源匹配，请保留原图人工核对。

## 结果

|条件|正例|v0.9.5 入围|joint 入围|v0.9.5 找回|joint 找回|误报变化|
|---|---:|---:|---:|---:|---:|---:|
|全部|480|294|325|157|176|0 → 1|
|0.15%–0.5%|160|58|79|22|25|0 → 0|
|0.8%–2%|160|107|114|52|62|0 → 0|
|2%–5%|160|129|132|83|89|0 → 1|
|复合|240|147|165|72|84|0 → 1|
|复合加变色与拉伸|240|147|160|85|92|0 → 0|

候选召回从 61.25% 升至 67.71%，配对重采样 5,000 次的增幅 95% 区间为 4.38 至 8.75 个百分点。最终召回 32.71% → 36.67%，按有无来源分层配对重采样 3,000 次的增幅区间为 2.29 至 5.83 个百分点。区间仅反映本图库下的查询抽样波动。144 张库外查询均未误报，唯一新增错误把一张纹理误归到了另一来源。最小裁剪档有 79 个原图入围，仅 25 个通过核验，仍有 135 个漏检。

joint 首轮命中 191 个原图，保留双通道后 295 个，再加入联合前 12 后 303 个，最后细窗口增至 325 个。全流程候选对从 19,018 增至 23,638，增加 24.3%。Mac 上单次墙钟时间为 458.20 和 804.08 秒。并发负载不同，新版多记录了候选轨迹，时间只供预算参考。两个模式均未跳过图片。

等额对照仅对进入排序的 552 个查询取前 8，其中 408 张有来源。微区、色偏、倒数排名融合、线性、神经网络和联合排序依次命中 102、137、153、170、173、173。神经网络与联合排序持平，比线性多 3 个。最终多找回的 19 个来自整套流程，无法全部归因于排序网络。

## 真实数据的适用范围

分别建两个 1,000 张图库。转传及翻拍合计 456 张查询，截图 147 张，每三张留一张原图在库外。V-SMUD 两条三平台路径共 384 个已知场景，换了参考图和传播顺序。UHDM 取 72 个未用过的屏幕翻拍场景。7 个 Flickr 账号的公开页面以未登录浏览器实际截屏，校验帖子 ID、原图和截图中心内容，固定 [帖子清单](phase11/posts.json)。动态网页可能失效或改变布局。截图均由同一类网站生成，不能推算其他网站或手机界面的效果。测试数据与缩略图不随源码分发。

两版各找回 256/256 个转传来源、43/48 个翻拍来源，均无误报。两版都从截图中找回 93/98，均有 4 对误报，涉及 3 个查询，其中 1 个无来源。603 个查询合计 392/402，201 个库外查询中有 1 个误报。复扫复用了全部查询，零张重新编码，逐对输出与证据一致。另用历史开发组的 216 个查询复查错位抑制，均找回 98/108，误报由 1 降为 0。这个历史组参与了规则设计，不能据此认定新场景的误报率下降。

## 复现

先按[第 9 阶段](PHASE9.md)与[第 8.5 阶段](PHASE85.md)准备历史数据，保留各阶段真值表、DINOv2 权重和局部检索矩阵。使用 Python 3.12，安装 local、research 依赖。截图重采还需 Playwright 和 Chrome。以下命令在项目根目录执行。B 指向历史工作目录，OLD 指向解压的 v0.9.5 的 src 目录。将 E 设为一个新目录，避免覆盖已有结果。计时示例使用 macOS。内置联合权重可直接用于扫描。

```sh
export E="$B/p11"
mkdir -p "$E"
python -m research.phase11.train "$B" "$E"
python -m research.phase11.parity "$B"
python -m research.phase11.prepare "$E" "$B"
python -m research.phase65.full "$E/test" "$B/p6" "$E/full"
PYTHONPATH="$OLD" /usr/bin/time -l python -m dataleak.cli "$E/full" --encoder robust --out "$E/control" >"$E/control.log" 2>&1
PYTHONPATH="$OLD" TRACE="$E/control-trace.json" python -m research.phase11.control "$E/full" --encoder robust --out "$E/observed"
TRACE="$E/trace.json" /usr/bin/time -l python -m research.phase11.trace "$E/full" --encoder joint --out "$E/joint" >"$E/joint.log" 2>&1
python -m research.phase11.evaluate "$E" "$B"
python -m research.phase11.real "$E" "$B"
python -m research.phase11.real "$E" "$B" --screens --fetch
for name in field screens; do
  PYTHONPATH="$OLD" python -m dataleak.cli "$E/$name/images" --encoder robust --out "$E/${name}95"
  for suffix in 11 -warm; do
    python -m dataleak.cli "$E/$name/images" --encoder joint --cache-dir "$E/$name-cache" --out "$E/$name$suffix"
  done
done
PYTHONPATH="$OLD" python -m dataleak.cli "$B/p85/confirm/images" --encoder robust --out "$E/history95"
python -m dataleak.cli "$B/p85/confirm/images" --encoder joint --out "$E/history11"
python -m research.phase11.evaluate "$E" "$B" --real
python -m research.phase11.report
```

训练脚本将权重写至 E，扫描使用安装包内的 joint.json。如需重训对照，请先比较两份文件并在独立源码副本中替换。重复生成各组数据和扫描报告时请使用新目录。SHA-256 校验的公开数据分段由真实数据脚本获取，遵守各数据源的许可。
