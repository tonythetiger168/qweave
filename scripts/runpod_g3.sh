#!/bin/bash
# G3 -- QSA on a second base model: openai/gpt-oss-20b (MoE, mxfp4, alternating
# 128-token sliding-window / full attention, learned attention sinks, 64 q / 8 kv heads, hdim 64).
# QSA runs only on the 12 full-attention layers (sliding layers keep vLLM's kernel) and passes
# the sinks to FA4 (learnable_sink). One 1x H100 pod: kernel check (+sinks), speed 32K/64K,
# RULER-style accuracy 33K/65K n=25, dense vs fa4:mean:512 (the Qwen3-4B default). Cap 110 min.
# Pushes to <hf-user>/qweave-runs under runs/<pod>_g3 after every step.
# Env: HF_TOKEN (RunPod secret), BRANCH, MODEL (default openai/gpt-oss-20b)
set -u
export PIP_ROOT_USER_ACTION=ignore HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
export VLLM_ENABLE_V1_MULTIPROCESSING=0
# flashinfer 0.7.3 JIT-builds its sampler with the venv nvcc (cu13) and fails on header mismatch (run osxee9jjucdpfj): use vLLM's torch sampler
export VLLM_USE_FLASHINFER_SAMPLER=0
OUT=/workspace/g3; mkdir -p $OUT
exec > >(tee -a $OUT/run.log) 2>&1
MODEL=${MODEL:-openai/gpt-oss-20b}
YARN=${YARN:-0}      # gpt-oss: native 128K YaRN in its config; no override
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
api.upload_folder(folder_path=os.environ["PUSH_DIR"], repo_id=repo, repo_type="dataset",
                  path_in_repo="runs/" + os.environ.get("RUNPOD_POD_ID", "local") + "_g3")
print("pushed ->", repo, flush=True)
PY
push() {   # upload a snapshot so files are not changing mid-upload; keep push errors visible
  local d; d=$(mktemp -d /workspace/push.XXXX) && cp -r $OUT/. $d/ && free -g > $d/mem.txt 2>&1
  PUSH_DIR=$d python /workspace/push.py > $OUT/push.out 2>&1 || echo "push failed $(date -u +%H:%M:%S)" >> $OUT/push_fail.txt
  rm -rf $d; }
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
ARMS=${ARMS:-"dense fa4:mean:512"}
echo "=== $(date -u +%H:%M:%S) download"; timeout 15m python -c "from huggingface_hub import snapshot_download as s; s('$MODEL')" > $OUT/download.log 2>&1; echo "download rc=$?"; push
mkdir -p $OUT/speed
step kernel 25m python phase4_llm/bench_qsa_vllm.py --stage kernel --out $OUT/speed --lens 32768 65536 --topks 64 --shape 64 8 64 --sinks 1
S="python phase4_llm/bench_qsa_vllm.py --model $MODEL --out $OUT/speed --lens 32768 65536 --gen-tokens 0 --yarn $YARN --arms $ARMS"
step speed  25m $S --stage e2e
step speedr 2m  $S --stage report
G="python phase4_llm/bench_g2_longctx.py --model $MODEL --out $OUT --lens 33000 65000 --n 25 --longbench 0 --yarn $YARN --arms ${GEN_ARMS:-$ARMS}"
step gen    55m $G --stage run
step report 2m  $G --stage report
date -u > $OUT/DONE
for i in 1 2 3 4 5; do push; grep -q pushed $OUT/push.out && break; sleep $(( i * 20 )); done
echo "=== $(date -u +%H:%M:%S) G3 finished"; cat $OUT/STAGES
