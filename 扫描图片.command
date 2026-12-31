#!/bin/zsh
set -eu
start_dir="$PWD"
cd "${0:A:h}"
python_bin="$PWD/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo '请按照 README.zh-CN.md 创建 .venv 环境并安装项目。'
  exit 1
fi
if (( $# > 0 )); then
  folder="$1"
  if [[ "$folder" != /* ]]; then folder="$start_dir/$folder"; fi
  mode="${2:-classic}"
else
  folder="$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "选择包含 train、val、test 中至少两个子目录的数据集")')" || exit 0
  mode="$(/usr/bin/osascript -e 'set picked to choose from list {"快速 · 传统查重", "大图库 · 仅完全相同", "照片 · DINOv2", "实验 · 候选排序与截图定位", "实验 · 高分辨率局部定位", "更多模式…"} with prompt "传统查重无需下载模型。视觉模式需要预先安装依赖和权重。" default items {"快速 · 传统查重"}' -e 'if picked is false then return "cancel"' -e 'return item 1 of picked')" || exit 0
  if [[ "$mode" == "更多模式…" ]]; then
    mode="$(/usr/bin/osascript -e 'set picked to choose from list {"实验 · 扩展局部定位", "实验 · 高分辨率局部定位", "实验 · 错切校正检索", "实验 · 原图尺度核验", "实验 · 局部一致性核验", "实验 · 截图与局部复核", "实验 · 联合排序与极端裁剪", "实验 · 复合裁剪与色偏检索", "实验 · 极端裁剪检索", "复扫 · 误报分层（本地缓存）", "实验 · 误报分层复核", "实验 · 极小裁剪搜索", "实验 · 候选排序与截图定位", "实验 · 密集局部检索", "实验 · 几何校正与局部匹配", "实验 · 跨域评分", "实验 · 跨域评分和旋转搜索", "实验 · 自适应轻量版", "实验 · 自适应 LightGlue", "实验 · 复合变换匹配", "实验 · 局部裁剪匹配", "实验 · 融合查重", "照片 · DINOv2", "照片 · DINOv2 + CLIP", "照片 · CLIP", "通用 · 严格双模型", "快速 · 传统查重"} with prompt "首次使用请选择传统查重。视觉模式需要先在终端安装依赖并下载相应权重。" default items {"快速 · 传统查重"}' -e 'if picked is false then return "cancel"' -e 'return item 1 of picked')" || exit 0
  fi
fi
case "$mode" in
  "大图库 · 仅完全相同"|exact) scan_flags=(--encoder exact);;
  "实验 · 扩展局部定位"|extended) scan_flags=(--encoder extended);;
  "实验 · 高分辨率局部定位"|native) scan_flags=(--encoder native);;
  "实验 · 错切校正检索"|shear) scan_flags=(--encoder shear);;
  "实验 · 原图尺度核验"|footprint) scan_flags=(--encoder footprint);;
  "实验 · 局部一致性核验"|consensus) scan_flags=(--encoder consensus);;
  "实验 · 截图与局部复核"|precise) scan_flags=(--encoder precise);;
  "实验 · 联合排序与极端裁剪"|joint) scan_flags=(--encoder joint);;
  "实验 · 复合裁剪与色偏检索"|robust) scan_flags=(--encoder robust);;
  "实验 · 极端裁剪检索"|micro) scan_flags=(--encoder micro);;
  "复扫 · 误报分层（本地缓存）"|cached)
    scan_flags=(--encoder priority)
    DATALEAK_CACHE_DIR="${DATALEAK_CACHE_DIR:-$HOME/Library/Caches/DataLeak-AI}"
    echo "将本地特征和核验结果保存在 $DATALEAK_CACHE_DIR"
    ;;
  "实验 · 误报分层复核"|priority) scan_flags=(--encoder priority);;
  "实验 · 极小裁剪搜索"|tiny) scan_flags=(--encoder tiny);;
  "实验 · 候选排序与截图定位"|efficient) scan_flags=(--encoder efficient);;
  "实验 · 密集局部检索"|retrieve) scan_flags=(--encoder retrieve);;
  "实验 · 几何校正与局部匹配"|rectify) scan_flags=(--encoder rectify);;
  "实验 · 跨域评分"|generalize) scan_flags=(--encoder generalize);;
  "实验 · 跨域评分和旋转搜索"|generalize-angle) scan_flags=(--encoder generalize-angle);;
  "实验 · 自适应轻量版"|adaptive) scan_flags=(--encoder adaptive);;
  "实验 · 自适应 LightGlue"|adaptive-glue) scan_flags=(--encoder adaptive-glue);;
  "实验 · 复合变换匹配"|hybrid) scan_flags=(--encoder hybrid);;
  "实验 · 局部裁剪匹配"|local) scan_flags=(--encoder local);;
  "实验 · 融合查重"|fusion) scan_flags=(--encoder fusion);;
  "照片 · DINOv2"|dinov2) scan_flags=(--encoder dinov2 --dino-min 0.746);;
  "照片 · DINOv2 + CLIP"|both) scan_flags=(--encoder both --dino-min 0.746 --clip-min 0.875);;
  "照片 · CLIP"|clip) scan_flags=(--encoder clip --clip-min 0.950);;
  "通用 · 严格双模型"|strict) scan_flags=(--encoder both);;
  "快速 · 传统查重"|classic) scan_flags=(--encoder classic);;
  cancel) exit 0;;
  *) echo "未知模式 $mode"; exit 1;;
esac
if [[ -n "${DATALEAK_CACHE_DIR:-}" ]]; then
  if [[ "$DATALEAK_CACHE_DIR" != /* ]]; then DATALEAK_CACHE_DIR="$start_dir/$DATALEAK_CACHE_DIR"; fi
  scan_flags+=(--cache-dir "$DATALEAK_CACHE_DIR")
fi
mkdir -p "$PWD/reports"
out="$(mktemp -d "$PWD/reports/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
echo "正在本地扫描，原图保持不变。模式 $mode"
PYTHONPATH="$PWD/src" "$python_bin" -m dataleak.cli "$folder" --progress --out "$out" "${scan_flags[@]}"
if [[ "${DATALEAK_NO_OPEN:-0}" != 1 ]]; then
  /usr/bin/open "$out/report.html"
fi
