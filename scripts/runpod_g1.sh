#!/bin/bash
# G1 -- QSA end-to-end prefill on Qwen3-4B, one 1x H100 pod (~1.5 h, <= ~US$7).
# Runs inside a venv (debian-owned packages in the runpod/pytorch image block
# 'pip install vllm' in the system env), pushes reports to <hf-user>/qweave-runs
# (private) under runs/<pod>_g1 every step and at the end, then stops the pod.
# Env: HF_TOKEN (RunPod secret), BRANCH (default main), MODEL (default Qwen/Qwen3-4B)
set -u
export PIP_ROOT_USER_ACTION=ignore HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
OUT=/workspace/g1; mkdir -p $OUT   # G1_ARGS: extra bench args, e.g. "--lens 32768 65536 130048 --yarn 4 --topks 16 32 64"
exec > >(tee -a $OUT/run.log) 2>&1
POD=${RUNPOD_POD_ID:-local}; MODEL=${MODEL:-Qwen/Qwen3-4B}
cd /workspace
[ -x /workspace/venv/bin/python ] || python3 -m venv /workspace/venv
export PATH=/workspace/venv/bin:$PATH VIRTUAL_ENV=/workspace/venv
pip install -q huggingface_hub
cat > /workspace/push_g1.py <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = api.whoami()["name"] + "/qweave-runs"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="/workspace/g1", repo_id=repo, repo_type="dataset",
                  path_in_repo="runs/" + os.environ.get("RUNPOD_POD_ID", "local") + "_g1")
print("pushed ->", repo, flush=True)
PY
push() { python /workspace/push_g1.py > /workspace/push.out 2>&1 || true; }
( while true; do sleep 120; push; done ) &
step() {   # step <name> <cmd...>
  local name=$1; shift; local t=$(date +%s)
  echo "=== $(date -u +%H:%M:%S) [$name] $*"
  "$@" > "$OUT/$name.log" 2>&1
  echo "$name rc=$? wall=$(( $(date +%s) - t ))s" | tee -a $OUT/STAGES; push
}
echo "=== $(date -u +%H:%M:%S) setup"; push
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $OUT/gpu.txt
timeout 25m pip install --progress-bar off vllm 2>&1 | tail -n +1 | grep -v "already satisfied" | tail -40 || echo "vllm install rc=$?"; push
timeout 10m pip install --progress-bar off transformers datasets accelerate 2>&1 | tail -5; push
rm -rf qweave && git clone -q --depth 1 -b "${BRANCH:-main}" https://github.com/tonythetiger168/qweave && cd qweave
git rev-parse HEAD > $OUT/commit.txt
pip list 2>/dev/null | grep -Ei "^(torch|vllm|transformers) " | tee $OUT/versions.txt
B="python phase4_llm/bench_g1_prefill.py --model $MODEL --out $OUT ${G1_ARGS:-}"
echo "=== $(date -u +%H:%M:%S) download"; timeout 15m python -c "from huggingface_hub import snapshot_download as s; s('$MODEL')" > $OUT/download.log 2>&1; echo "download rc=$?"; push
step hf     $B --stage hf
step ppl    $B --stage ppl
step vllm   $B --stage vllm
step kernel $B --stage kernel
step report $B --stage report
date -u > $OUT/DONE
for i in 1 2 3 4 5; do python /workspace/push_g1.py && break; sleep $(( i * 20 )); done
echo "=== $(date -u +%H:%M:%S) G1 finished"; cat $OUT/STAGES
