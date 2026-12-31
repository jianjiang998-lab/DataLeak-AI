# DataLeak AI · 图片数据集泄漏检查

[English](README.md) · [下载 v0.30.0](https://github.com/jianjiang998-lab/DataLeak-AI/releases/tag/v0.30.0) · [研究记录](docs/history.zh-CN.md) · [MIT 许可证](LICENSE)

**训练集里的照片，有没有被裁剪、翻转后放进测试集？** DataLeak AI 在本机比较训练集、验证集和测试集，生成可逐对核验的离线报告。你可以放大匹配区域、标记误报，再导出复核结果。

![手写数字旋转副本的离线复核界面](docs/preview.png)

**[在线复核 24 对示例](https://jianjiang998-lab.github.io/DataLeak-AI/demo.html)**，也可以在 [演示首页](https://jianjiang998-lab.github.io/DataLeak-AI/#zh) 切换语言。默认生成中文报告，添加 `--lang en` 可生成英文报告。离线体验时可以单独下载 Release 中的 HTML，或下载并解压源码包，用浏览器打开 [docs/demo.html](docs/demo.html)。在[实验总览](docs/index.html)中可以查看不同数据集的对照和局部定位结果。

## Apple Silicon 桌面预览版

[下载 Mac 应用](https://github.com/jianjiang998-lab/DataLeak-AI/releases/download/v0.30.0/DataLeak-AI-v0.30.0-macOS-arm64.zip)，适用于 macOS 14 及以上。解压后选择或拖入数据集文件夹，支持基础查重和仅完全相同两种模式，无需安装 Python。应用使用本地签名，**未经 Apple 公证**，系统可能阻止打开。如遇限制，可[本地构建](desktop/macos/README.md)或使用下方命令行。报告在应用的“报告文件夹”中，包含路径和缩略图。

## 第一次扫描

推荐 Python 3.12。在项目根目录打开终端，macOS 和 Linux 用户运行以下命令。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
dataleak "/path/to/dataset" --out reports/first
```

Windows 用户可在 PowerShell 中用 `py -3.12 -m venv .venv` 创建环境，再用 `.venv\Scripts\Activate.ps1` 激活。只用命令行时，也可以下载 Release 里的 wheel，在下载目录运行 `python -m pip install dataleak_ai-0.30.0-py3-none-any.whl`。

把示例路径替换为数据集根目录。以下三个文件夹至少需要两个，可以保留类别子目录。

```text
dataset/
├── train/cats/a.jpg
├── val/cats/b.jpg
└── test/cats/c.jpg
```

在 Mac 上，完成源码安装后可以双击 [扫描图片.command](扫描图片.command)，首次使用选「快速 · 传统查重」。如果系统限制启动脚本，使用上面的命令行即可。

打开 `reports/first/report.html`，逐对确认或排除误报，关闭前导出判断。建议保留顺序为测试集、验证集、训练集。**扫描器不会移动或删除原图。** 每次使用新输出目录。HTML 含缩略图，`findings.json` 含相对文件名，请将私人数据的扫描报告留在本机。

## 复核与续审

运行 `dataleak "/path/to/dataset" --progress --open` 可以查看扫描阶段并在完成后打开报告。省略 `--out` 时，连续扫描会依次写入 `reports/audit`、`reports/audit-2` 等目录。指定已有报告路径会在扫描前提醒，旧结果保持不变。

可按任一侧文件名或路径筛选。用左右方向键切换图片对，**Y** 确认同源，**N** 排除误报。点「撤销」可以退回上一次判断。关闭报告前导出 `review.json`，下次打开同一份 HTML，点击「导入判断」即可续审。导入会逐对核对，判断不会自动写入浏览器存储。

## 导出表格和自动检查

报告里的 **CSV** 只导出当前筛选结果及复核状态。若要稍后继续复核，请使用完整 JSON 导出。两种文件都含路径，请妥善保管。CSV 对可能被表格软件识别为公式的值加单引号前缀。

```sh
dataleak ./dataset --json --fail-on exact --fail-on-skipped
```

扫描完成后，标准输出给出一条 JSON 摘要，包含各项数量、报告路径和 `failed_checks`，进度写入标准错误。默认扫描完成返回 0。上例在发现完全相同的文件或有文件读取失败时，先保存两份报告再返回 1。改用 `--fail-on any` 会把待人工复核的匹配也计入。参数或扫描出错时返回 2。

## 选择检测模式

| 使用场景 | 模式 | 需要准备 |
|---|---|---|
| 完全相同、镜像、轻微旋转、近似副本 | `classic`，默认 | 基础安装，无需模型 |
| 仅检查字节完全相同的文件，最多 100,000 张 | `exact` | 基础安装，无需模型 |
| 照片相似度 | `dinov2`、`clip`、`both` | vision 依赖与对应权重 |
| 截图及局部几何核验 | `efficient` | local 依赖与 DINOv2 |
| 极小裁剪和局部定位 | `native`，实验性 | local 依赖与 DINOv2，耗时较长 |
| 原有补查未命中时再核对两个来源 | `extended`，实验性 | 与 native 相同，额外执行局部核验 |

用 `--encoder extended` 开启额外核验，命中后可按“第二轮补查”筛选。原有五个补查候选和核验阈值保持不变。[对照和局限](research/PHASE28.md)

在源码目录中运行以下命令，首次使用高分辨率局部定位。

```sh
python -m pip install ".[local]"
dataleak "/path/to/dataset" --encoder native --download --out reports/crops
```

`--download` 允许下载缺失权重到 `.models/`，准备好后可以去掉该参数离线使用。Mac 启动器使用项目的 `.venv` 和已有权重。可用 `--device cpu`、`mps` 或 `cuda` 指定设备。[更多模式与缓存配置](docs/history.zh-CN.md)

[局部评分研究](research/PHASE29.md)对照了两种实验模型，目前仅供研究回放。

## Beta 实测

用 800 张图库图片和 240 张查询进行完整扫描，半数查询的原图在图库里。裁剪实际保留了原图 **0.10% 至 0.20%** 的面积，随后进行了复合变换。

| 方法 | 来源正确 | 位置也正确 | 错来源 | 同源错位 |
|---|---:|---:|---:|---:|
| v0.19.5 · shear | 22/120 | 19/120 | 3 | 3 |
| v0.25.5 Beta · native | 42/120 | 41/120 | 2 | 1 |

查询来自真实场景原图上的模拟裁剪。最小面积档 0.10% 至 0.13% 仅定位正确 7/40。未检出匹配仍可能存在泄漏，建议人工核验所有命中。[方法与限制](research/PHASE25.md) · [逐对结果](research/results/phase25/scenes/pairs.csv) · [多尺度消融](research/PHASE27.md)

支持 JPEG、PNG、WebP、BMP、TIFF，读取首帧。跳过超过 4000 万像素的图片。基础模式最多 10,000 张，native 最多 12,000 张，最多输出 5,000 对。[十万张测试](research/PHASE30.md)使用小尺寸合成 PNG，仅适用于 `--encoder exact`。

## 开发与来源

[参与开发及测试](CONTRIBUTING.md) · [泄漏对模型得分的影响](research/PROTOCOL.md) · [历次研究记录](docs/history.zh-CN.md) · [第三方材料](NOTICE.md)

项目原创代码采用 [MIT 许可证](LICENSE)。演示中的手写数字改编自 [UCI 数据集](research/PROTOCOL.md)，按 CC BY 4.0 标注来源。外部模型权重和照片数据集需另行获取。
