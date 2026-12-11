#!/bin/bash
# G1c -- QSA inside vLLM on Qwen3-4B, one 1x H100 pod (~45 min, cap 70 min, <= ~US$5.5).
# Same layout as runpod_g1.sh: venv, pinned vLLM 0.34.0 (G1b version), pushes to
# <hf-user>/qweave-runs (private) under runs/<pod>_g1c after every step, then stops.
# Env: HF_TOKEN (RunPod secret), BRANCH (default main), MODEL (default Qwen/Qwen3-4B)
set -u
export PIP_ROOT_USER_ACTION=ignore HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0
# flashinfer 0.7.3 JIT-builds its sampler with the venv nvcc (cu13) and fails on header mismatch (run osxee9jjucdpfj): use vLLM's torch sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
OUT=/workspace/g1c; mkdir -p $OUT
exec > >(tee -a $OUT/run.log) 2>&1
MODEL=${MODEL:-Qwen/Qwen3-4B}
cd /workspace
[ -x /workspace/venv/bin/python ] || python3 -m venv /workspace/venv
export PATH=/workspace/venv/bin:$PATH VIRTUAL_ENV=/workspace/venv
pip install -q huggingface_hub
cat > /workspace/push.py <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = api.whoami()["name"] + "/qweave-runs"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="/workspace/g1c", repo_id=repo, repo_type="dataset",
                  path_in_repo="runs/" + os.environ.get("RUNPOD_POD_ID", "local") + "_g1c")
print("pushed ->", repo, flush=True)
PY
push() { python /workspace/push.py > /workspace/push.out 2>&1 || true; }
( while true; do sleep 120; push; done ) &
step() {   # step <name> <timeout> <cmd...>
  local name=$1 to=$2; shift 2; local t=$(date +%s)
  echo "=== $(date -u +%H:%M:%S) [$name] $*"
  timeout $to "$@" > "$OUT/$name.log" 2>&1
  echo "$name rc=$? wall=$(( $(date +%s) - t ))s" | tee -a $OUT/STAGES; push
}
echo "=== $(date -u +%H:%M:%S) setup"; push
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
echo "=== $(date -u +%H:%M:%S) pip vllm"
timeout 25m pip install --progress-bar off vllm==0.34.0 2>&1 | grep -v "already satisfied" | tail -30 || echo "vllm install rc=$?"; push
timeout 10m pip install --progress-bar off transformers datasets accelerate 2>&1 | tail -5; push
rm -rf qweave && git clone -q --depth 1 -b "${BRANCH:-main}" https://github.com/tonythetiger168/qweave && cd qweave
git rev-parse HEAD > $OUT/commit.txt
pip list 2>/dev/null | grep -Ei "^(torch|vllm|transformers|nvidia-cutlass-dsl) " | tee $OUT/versions.txt
B="python phase4_llm/bench_qsa_vllm.py --model $MODEL --out $OUT ${G1C_ARGS:-}"
echo "=== $(date -u +%H:%M:%S) download"; timeout 15m python -c "from huggingface_hub import snapshot_download as s; s('$MODEL')" > $OUT/download.log 2>&1; echo "download rc=$?"; push
step kernel 15m $B --stage kernel
step e2e    30m $B --stage e2e
step report 2m  $B --stage report
date -u > $OUT/DONE
for i in 1 2 3 4 5; do python /workspace/push.py && break; sleep $(( i * 20 )); done
echo "=== $(date -u +%H:%M:%S) G1c finished"; cat $OUT/STAGES
