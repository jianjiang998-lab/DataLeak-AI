# 第 24 与 24.5 阶段 · 核验细节的空间分布

[交互报告](../docs/localization.html) · [首组回放](results/phase24/coco/verified.csv) · [弱纹理测试](results/phase24/stress/verified.csv) · [配对记录](results/phase24/stress/pairs.csv) · [配对区间](results/phase24/stress/summary.json)

## 实测

每组图库 800 张。按像素取整后的实际面积分档，查询中各半来源在库与不在库。统计同源错位时只看正确来源中的位置错误。另列所有不同来源的配对。

|数据与版本|来源入围|来源正确|位置也正确|错误来源|同源错位|
|---|---:|---:|---:|---:|---:|
|首组 v0.19.5|127|72|67 / 240|0|5|
|首组 v0.23.5|157|122|115 / 240|0|7|
|首组 v0.24.5 回放|157|121|115 / 240|0|6|
|弱纹理组 v0.19.5|190|66|65 / 360|4|1|
|弱纹理组 v0.23.5 回放|229|151|150 / 360|3|1|
|弱纹理组 v0.24.5|229|150|150 / 360|2|0|

弱纹理组 720 个查询来自历史 COCO 库外池，与首组来源互斥。半数取合格窗口中首个，半数从三个窗口选取中心最平滑者，排除中心亮度标准差低于 1 的窗口。变换是程序生成的。最小面积档 0.10% 至 0.13% 定位正确 18 → 46 / 120。全组定位召回提升 23.61 个百分点，配对重采样 95% 区间为 19.17 至 28.06 个百分点。两版错来源分别为 4 和 2，数量少，不能据此推断普遍误报率。全部 720 个查询的缓存复扫一致。

## 规则

在查看首组输出前，根据第 23 阶段反例确定检查。对于细节分达到 0.90 的高分 tiny 匹配，使用归一化四边形换算等面积边长。仅在证据图上边长不超过 48 像素时检查。在九个分区中比较整体相关性与分区中位数，结合平移重复峰、弱分区、颜色与亮度残差拒绝歧义匹配。参数见 [guard.py](../src/dataleak/guard.py)。首组回放只拒绝一个错位，仍有六个同源位置错误。

## 复现

使用 v0.24.5、已解压的 V195 源码及[第 23.5 阶段](PHASE23.md)工作目录。保留过滤前的配对，重放和实际输出逐项比较。

```sh
P="$B/p245"
python -m research.phase245.prepare "$P" "$B"
PYTHONPATH="$V195" TRACE="$P/base.json" python -m research.phase21.observe "$P/test/images" --encoder shear --out "$P/base"
TRACE="$P/new.json" python -m research.phase24.record "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/new"
python -m dataleak.cli "$P/test/images" --encoder native --cache-dir "$P/cache" --out "$P/warm"
python -m research.phase24.evaluate "$B"
python -m research.phase235.examples "$P" COCO "$P/check.html"
python -m research.phase21.report
```
