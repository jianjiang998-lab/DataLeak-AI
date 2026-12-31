# 第 30 阶段 · Apple Silicon 客户端与十万张完全重复检测

新增 `--encoder exact`。读取并校验图片后按文件摘要分组，只生成跨集合配对，仅为命中图片创建缩略图。按 train、val、test 的顺序保留左右方向，建议优先保留测试集。即使文件同源，重新压缩或调整大小后字节也会变化。该模式不处理视觉相似性。

## 实测范围

在 16 GB Apple Silicon Mac 上生成 100,000 张 16 × 16 的 RGB PNG 文件，按 80,000 / 10,000 / 10,000 划分。训练集有 25 张复制到验证集、75 张复制到测试集。总图片数包含这 100 个副本。使用独立的文件编号规则核对每一对。

| 运行方式 | 实际文件 | 正确配对 | 误报 | 跳过 | 单次耗时 |
|---|---:|---:|---:|---:|---:|
| 本地 Python 命令行 | 100,000 | 100/100 | 0 | 0 | 8.90 秒 |
| 解压后桌面包的自测入口 | 100,000 | 100/100 | 0 | 0 | 9.93 秒 |

命令行进程的最大常驻内存为 246,546,432 字节。两个测试使用同一批文件，系统缓存和运行顺序会影响用时。报告生成包含在计时内，浏览器打开和交互不在内。实际照片解码和磁盘读取通常更慢。未验证十万张图库的相似图匹配、DINOv2 和极端裁剪。输出仍限制在 5,000 对以内。

## 复现

使用新目录，脚本会生成十万个小文件。桌面程序可按[构建说明](../desktop/macos/README.md)生成。

```sh
python -m research.phase30.scale create "$P/100k"
/usr/bin/time -lp dataleak "$P/100k" --encoder exact --json --progress --lang en --out "$P/large"
python -m research.phase30.scale verify "$P/large"
/usr/bin/time -lp "DataLeak AI.app/Contents/MacOS/DataLeak" --self-test-exact "$P/100k" "$P/app"
python -m research.phase30.scale verify "$P/app"
```
