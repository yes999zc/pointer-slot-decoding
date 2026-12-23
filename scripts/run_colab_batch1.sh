#!/usr/bin/env bash
# Reusable Colab L4 orchestrator for Pointer-Slot Decoding (PSD) Phase 2B Batch 1.
# Safety & session isolation rules:
#   - Session name is strictly pinned to `psd-batch1-l4` on `--gpu L4`.
#   - NEVER touches any `vesta-*` session or runs global `colab stop --all`.
#   - Uses detached `nohup` execution so websocket blips never interrupt training.
#   - Checks `colab usage` after every completed task against a hard CU circuit breaker.
#   - Pulls each task's `results_summary.json` locally immediately upon completion.
set -euo pipefail

COLAB_BIN="${COLAB_BIN:-colab}"
SESSION_NAME="psd-batch1-l4"
GPU_TYPE="L4"
MAX_NET_CU="${MAX_NET_CU:-28.5}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
POLL_SEC="${POLL_SEC:-120}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_LOCAL="${REPO_ROOT}/experiments/batch1_03b"
BUNDLE_TAR="/tmp/psd_batch1_code.tar.gz"
TMP_DIR="$(mktemp -d)"

TASKS=(
  "mnn_pocket_03b_mcp_ar"
  "mnn_pocket_03b_mcp_psd"
  "mnn_pocket_03b_gui_ar"
  "mnn_pocket_03b_gui_psd"
  "a2_route_first"
  "a2_no_margin"
  "a2_no_rms"
  "a2_lower_bound"
  "a3_freeze_stage1"
  "a3_no_kl_anchor"
  "a4_cf000_shuffle_on"
  "a4_cf025_shuffle_off"
  "a4_cf000_shuffle_off"
)

get_cu_balance() {
  "${COLAB_BIN}" usage | awk '/Current balance:/ {print $3}'
}

stop_psd_session() {
  echo "[BATCH1] Stopping ONLY ${SESSION_NAME}..."
  "${COLAB_BIN}" stop -s "${SESSION_NAME}" || true
  echo "[BATCH1] Active sessions check:"
  "${COLAB_BIN}" sessions || true
  rm -rf "${TMP_DIR}"
}

check_circuit_breaker() {
  local initial_balance="$1"
  local cur_cu
  cur_cu="$(get_cu_balance)"
  local burned
  burned="$(python3 -c "print(round(float('${initial_balance}') - float('${cur_cu}'), 3))")"
  echo "[BATCH1] CU Ledger -> start=${initial_balance}, now=${cur_cu}, net_burned=${burned} / limit=${MAX_NET_CU}"
  local exceeded
  exceeded="$(python3 -c "print(1 if float('${burned}') >= float('${MAX_NET_CU}') else 0)")"
  if [ "${exceeded}" -eq 1 ]; then
    echo "[BATCH1] HARD COST-STOP CIRCUIT BREAKER TRIGGERED (${burned} >= ${MAX_NET_CU} CU)!"
    stop_psd_session
    exit 2
  fi
}

pull_completed_results() {
  for TASK in "${TASKS[@]}"; do
    local local_json="${OUT_LOCAL}/${TASK}/results_summary.json"
    if [ -f "${local_json}" ]; then
      continue
    fi
    if "${COLAB_BIN}" download -s "${SESSION_NAME}" \
      "/content/psd_batch1_out/${TASK}/results_summary.json" \
      "${local_json}" 2>/dev/null; then
      echo "[BATCH1] Pulled ${local_json}"
    fi
  done
}

mkdir -p "${OUT_LOCAL}"

echo "================================================================"
echo "[BATCH1] Pre-flight check & CU recording"
echo "================================================================"
"${COLAB_BIN}" sessions
INITIAL_BALANCE="$(get_cu_balance)"
echo "[BATCH1] Starting CU balance: ${INITIAL_BALANCE}"

echo "[BATCH1] Packing minimal code bundle (no weights/data)..."
tar -czf "${BUNDLE_TAR}" -C "${REPO_ROOT}" \
  pyproject.toml src configs scripts/remote_run_batch1.py
ls -lh "${BUNDLE_TAR}"

echo "[BATCH1] Launching Colab ${GPU_TYPE} session: ${SESSION_NAME}"
"${COLAB_BIN}" new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}"
trap 'stop_psd_session' EXIT

cat > "${TMP_DIR}/run_batch1_remote.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/psd_repo /content/psd_batch1_out /content/psd_ckpts
tar -xzf /content/psd_batch1_code.tar.gz -C /content/psd_repo
rm -f /content/BATCH1_DONE.flag /content/BATCH1_FAILED.flag

python3 - <<'PY'
import os, subprocess, sys, time
from packaging.version import Version
def need_install():
    try:
        import transformers, peft, safetensors, huggingface_hub, yaml, scipy
        if Version(transformers.__version__) < Version("4.51.0"):
            return True
        from transformers import Qwen3ForCausalLM  # noqa: F401
        return False
    except Exception:
        return True
if need_install():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=4.51.0", "peft>=0.14.0", "safetensors>=0.4.5",
        "accelerate>=1.0.0", "huggingface_hub>=0.28.0", "pyyaml>=6.0.1", "scipy>=1.12.0",
    ])
from huggingface_hub import snapshot_download
if not os.path.exists("/content/base_model/model.safetensors"):
    snapshot_download(repo_id="taobao-mnn/MNN-Pocket-0.3B", local_dir="/content/base_model")
PY

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/content/psd_repo/src:/content/psd_repo
python3 -u /content/psd_repo/scripts/remote_run_batch1.py \
  --mode probe \
  --model-path /content/base_model \
  --out-dir /content/psd_batch1_out \
  --device cuda

if python3 -u /content/psd_repo/scripts/remote_run_batch1.py \
  --mode all \
  --model-path /content/base_model \
  --out-dir /content/psd_batch1_out \
  --ckpt-dir /content/psd_ckpts \
  --device cuda \
  --micro-batch-size "${MICRO_BATCH_SIZE}" \
  --resume; then
  touch /content/BATCH1_DONE.flag
else
  touch /content/BATCH1_FAILED.flag
  exit 1
fi
EOF

cat > "${TMP_DIR}/launch.py" <<'PY'
import subprocess, time
subprocess.run(["chmod", "+x", "/content/run_batch1_remote.sh"], check=True)
subprocess.Popen("nohup bash /content/run_batch1_remote.sh > /content/batch1.log 2>&1 < /dev/null &", shell=True)
time.sleep(3)
out = subprocess.run(["pgrep", "-af", "run_batch1_remote.sh|remote_run_batch1.py"], capture_output=True, text=True)
print(out.stdout.strip())
PY

cat > "${TMP_DIR}/poll.py" <<'PY'
import os, subprocess
done = os.path.exists("/content/BATCH1_DONE.flag")
fail = os.path.exists("/content/BATCH1_FAILED.flag")
p = subprocess.run(["pgrep", "-af", "run_batch1_remote.sh|remote_run_batch1.py"], capture_output=True, text=True)
print(f"DONE={done} FAIL={fail} ALIVE={bool(p.stdout.strip())}")
if os.path.exists("/content/batch1.log"):
    lines = open("/content/batch1.log", errors="replace").read().splitlines()
    print("\n".join(lines[-10:]))
PY

"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${BUNDLE_TAR}" /content/psd_batch1_code.tar.gz
"${COLAB_BIN}" upload -s "${SESSION_NAME}" "${TMP_DIR}/run_batch1_remote.sh" /content/run_batch1_remote.sh
"${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 40 -f "${TMP_DIR}/launch.py"

while true; do
  sleep "${POLL_SEC}"
  STATUS="$("${COLAB_BIN}" exec -s "${SESSION_NAME}" --timeout 40 -f "${TMP_DIR}/poll.py" || true)"
  echo "${STATUS}"
  pull_completed_results
  check_circuit_breaker "${INITIAL_BALANCE}"
  if echo "${STATUS}" | grep -q "DONE=True"; then
    break
  fi
  if echo "${STATUS}" | grep -q "FAIL=True"; then
    echo "[BATCH1] Remote runner failed! Check remote /content/batch1.log"
    exit 1
  fi
done

pull_completed_results
FINAL_BALANCE="$(get_cu_balance)"
echo "================================================================"
echo "[BATCH1] ALL TASKS COMPLETED! Start CU=${INITIAL_BALANCE}, End CU=${FINAL_BALANCE}"
echo "================================================================"
