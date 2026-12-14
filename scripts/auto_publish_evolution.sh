#!/usr/bin/env bash
set -euo pipefail

# 自动同步 AutoTango 演进资产 -> 25项全链路单测 -> 零敏感信息门禁 -> 自动 commit & push 至 GitCode
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

bash "${SCRIPT_DIR}/sync_from_workspace.sh"

cd "${RELEASE_ROOT}"

# Strict Zero-Secret / Zero-PII / Zero-Internal-IP gate before any git commit/push
if grep -rnE "zhouhuaman|AIzaSy|122\.9\.130|192\.168\.45|116\.204\.93|193\.112\.219|c00939328|d3hUFXzM|Admin@9000|sk-[a-zA-Z0-9]{16}" autotango/; then
  echo "ABORT: PII/secret leak detected in autotango/; push blocked!" >&2
  exit 2
fi

if [[ -z "$(git status --porcelain)" ]]; then
  echo "NO_CHANGES: AutoTango GitCode release repo is already up to date."
  exit 0
fi

SUMMARY="$(python3 - <<'PY'
import json
kb = json.load(open("autotango/assets/kir_knowledge_base.json"))
atoms = kb.get("atoms", kb) if isinstance(kb, dict) else kb
rsi = [a for a in atoms if str(a.get("atom_id", "")).startswith("KIR-RSI-")]
ltm = json.load(open("autotango/assets/long_term_memory.json"))
traj = ltm.get("total_proven_trajectories", len(ltm.get("proven_trajectories", [])))
anti = ltm.get("total_learned_antipatterns", len(ltm.get("learned_antipatterns", [])))
ep_lines = sum(1 for ln in open("autotango/assets/episodic_ledger.jsonl") if ln.strip())
print(f"KIR={len(atoms)} (RSI={len(rsi)}), LTM={traj} traj/{anti} anti, episodes={ep_lines}")
PY
)"

git add -A
git commit -m "chore(rsi): sync live AutoTango evolution (${SUMMARY})"
git push origin main
echo "PUBLISHED_OK: ${SUMMARY}"
