#!/usr/bin/env bash
set -euo pipefail

# 从打榜主工作区同步最新演进的 autotango 源码与脱敏 RSI 资产至 GitCode 发布仓
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${RELEASE_ROOT}/../.." && pwd)"

if [[ ! -d "${WORKSPACE_ROOT}/autotango" ]]; then
  echo "ERROR: 未找到工作区 autotango 目录: ${WORKSPACE_ROOT}/autotango" >&2
  exit 1
fi

echo "[1/3] 正在从工作区同步 autotango 代码与最新 RSI 资产..."
rsync -a --delete \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.DS_Store' \
  "${WORKSPACE_ROOT}/autotango/" "${RELEASE_ROOT}/autotango/"
cp "${WORKSPACE_ROOT}/autotango/ARCHITECTURE.md" "${RELEASE_ROOT}/ARCHITECTURE.md"

echo "[2/3] 正在独立仓库环境运行 13 项全链路单测与 Zero-Secret 脱敏审计..."
cd "${RELEASE_ROOT}"
python3 -m unittest discover -s autotango/tests -v

echo "[3/3] 同步与审计全部通过！可执行 git status / git commit / git push 推送演进资产。"
