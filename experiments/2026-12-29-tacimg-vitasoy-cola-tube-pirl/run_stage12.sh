#!/usr/bin/env bash
# Host entrypoint: build/publish the experiment image or run Stage 1 -> Stage 2.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/../.." && pwd)"
EXPERIMENT="2026-12-29-tacimg-vitasoy-cola-tube-pirl"
BASE_IMAGE="ccr.ccs.tencentyun.com/vtla/vtla:0.12.0"
IMAGE="ccr.ccs.tencentyun.com/vtla/vtla:0.12.1"
OUT="$WORKSPACE/results/$EXPERIMENT"
TOOLS="$SCRIPT_DIR/tools"
MODE="${1:---dry-run}"

die() { echo "ERROR: $*" >&2; exit 1; }

case "$MODE" in
  --help|-h)
    cat <<EOF
Usage:
  bash $0 --dry-run
  bash $0 --check
  bash $0 --build
  bash $0 --push
  bash $0 --build-and-push
  tmux new -s $EXPERIMENT
  bash $0 --run

Image: $IMAGE (immutable base: $BASE_IMAGE)
Training: Stage 1 0->200, then Stage 2 200->400.
Uploads: only completed action-expert LoRA adapters at every 100 steps.
Retention: all complete 100-step checkpoints plus the two newest complete points.
HF repo: <HF_TOKEN owner>/$EXPERIMENT, created public from .env HF_TOKEN.
EOF
    exit 0
    ;;
  --dry-run|--check|--build|--push|--build-and-push|--run) ;;
  *) die "Unknown mode: $MODE" ;;
esac

if [[ "$MODE" == --dry-run ]]; then
  echo "Docker image: $IMAGE"
  echo "Base image: $BASE_IMAGE (pull disabled during build)"
  echo "Stage 1: 0 -> 200; Stage 2: 200 -> 400; synchronous RLinf; 8 GPUs from YAML"
  echo "Force reward: normalized branch enabled in Stage 2; legacy force_bonus is mutually exclusive"
  echo "HF: public repository derived from HF_TOKEN owner; adapter-only upload at steps 100, 200, 300, 400"
  echo "Retention: every complete multiple of 100 plus the newest two complete checkpoints"
  exit 0
fi

if [[ "$MODE" == --check ]]; then
  command -v bash >/dev/null || die "Missing bash"
  command -v sha256sum >/dev/null || die "Missing sha256sum"
  command -v python3 >/dev/null || die "Missing python3"
  bash -n "$0"
  python3 -m py_compile "$TOOLS/prepare_image.py" "$TOOLS/maintain.py"
  cd "$WORKSPACE"
  test -f "$SCRIPT_DIR/Dockerfile"
  test -f "$WORKSPACE/RLinf/examples/embodiment/config/$EXPERIMENT/stage1.yaml"
  test -f "$WORKSPACE/RLinf/examples/embodiment/config/$EXPERIMENT/stage2.yaml"
  python3 - <<'PY'
import json
from pathlib import Path
import yaml

root = Path.cwd()
experiment = root / "experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl"
for name in ("stage1.yaml", "stage2.yaml"):
    yaml.safe_load((root / "RLinf/examples/embodiment/config/2026-12-29-tacimg-vitasoy-cola-tube-pirl" / name).read_text())
for path in root.glob("Tabero_X/benchmarks/datasets/realworld/config/**/*"):
    if path.is_file() and path.suffix == ".json":
        json.loads(path.read_text())
assert (experiment / "Dockerfile").is_file()
print("STATIC_CHECK_OK")
PY
  echo "No Docker daemon or training was invoked by --check."
  exit 0
fi

if [[ "$MODE" == --build || "$MODE" == --build-and-push ]]; then
  python3 "$TOOLS/prepare_image.py" --build
fi
if [[ "$MODE" == --push || "$MODE" == --build-and-push ]]; then
  python3 "$TOOLS/prepare_image.py" --push
fi
[[ "$MODE" != --build && "$MODE" != --push && "$MODE" != --build-and-push ]] || exit 0

[[ "$MODE" == --run ]] || die "Unhandled mode: $MODE"
[[ -n "${TMUX:-}" ]] || die "Run --run inside a named host tmux session"
command -v docker >/dev/null || die "Missing docker"
command -v flock >/dev/null || die "Missing flock"
command -v nvidia-smi >/dev/null || die "Missing nvidia-smi"
mkdir -p "$OUT/_launcher" "$OUT/runtime/tmp" "$WORKSPACE/Record/experiments"
exec 9>"$OUT/_launcher/launcher.lock"
flock -n 9 || die "Another launcher is already using $OUT"

ENV_FILE="${TABERO_ENV_FILE:-$WORKSPACE/.env}"
[[ -f "$ENV_FILE" ]] || die "Missing .env file: $ENV_FILE"
set -a
source <(sed -n -E '/^[[:space:]]*(export[[:space:]]+)?(HF_TOKEN|SWANLAB_API_KEY|SWANLAB_WORKSPACE|HTTP_PROXY|HTTPS_PROXY|NO_PROXY|http_proxy|https_proxy|no_proxy)=/p' "$ENV_FILE")
set +a
: "${HF_TOKEN:?Set HF_TOKEN in .env}"
: "${SWANLAB_API_KEY:?Set SWANLAB_API_KEY in .env}"
: "${SWANLAB_WORKSPACE:?Set SWANLAB_WORKSPACE in .env}"

IMAGE_VERSION="$(docker image inspect "$IMAGE" --format '{{index .Config.Labels "org.vtla.version"}}')"
[[ "$IMAGE_VERSION" == 0.12.1 ]] || die "Expected local image label 0.12.1, got $IMAGE_VERSION"

GPU_ARGS=(--gpus all)
if [[ -n "${TACIMG_GPU_UUIDS:-}" ]]; then
  GPU_ARGS=(--gpus "device=$TACIMG_GPU_UUIDS")
fi
CONTAINER="${EXPERIMENT}-$$"
cleanup() { docker stop --time 30 "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

REPORT="$WORKSPACE/Record/experiments/$(date +%Y-%m-%d-%H-%M-%S)-tacimg-vitasoy-cola-tube-pirl.md"
cat >"$REPORT" <<EOF
# $EXPERIMENT

Started: $(date -Is)
Image: $IMAGE
Base image: $BASE_IMAGE
Contract: experiments/$EXPERIMENT/Readme.md
Order: Stage 1 0->200, then Stage 2 200->400.
HF repository: resolved from HF_TOKEN inside the container; public; adapter-only uploads.
Checkpoint retention: every complete multiple of 100 plus the two newest complete points.
Logs: $OUT/_launcher and $OUT/train
EOF

set +e
docker run --rm --init --name "$CONTAINER" "${GPU_ARGS[@]}" \
  --network host --ipc host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ALLOW_ROOT=1 -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_TOKEN -e SWANLAB_API_KEY -e SWANLAB_WORKSPACE \
  -e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY -e http_proxy -e https_proxy -e no_proxy \
  -e "ROOT=/root/VTLA-RL" -e "TACIMG_RUN_DIR=/root/VTLA-RL/results/$EXPERIMENT" \
  -v "$WORKSPACE/models:/root/VTLA-RL/models:ro" \
  -v "$OUT:/root/VTLA-RL/results/$EXPERIMENT" \
  -v "$WORKSPACE/Record:/root/VTLA-RL/Record" \
  -v "$OUT/runtime/tmp:/tmp" \
  --entrypoint bash "$IMAGE" -lc '
    set -Eeuo pipefail
    source /root/VTLA-RL/docker/env_setup/rlinf.sh
    export PYTHONPATH="/root/VTLA-RL/T2-VLA/src:/root/VTLA-RL/Tabero_X:${PYTHONPATH:-}"
    cd /root/VTLA-RL/RLinf
    maint=/root/VTLA-RL/experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/tools/maintain.py
    launcher=/root/VTLA-RL/results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/_launcher
    /root/VTLA-RL/RLinf/.venv/bin/python "$maint" prepare-hf
    repo_id="$(/root/VTLA-RL/RLinf/.venv/bin/python - <<"PY"
import json
from pathlib import Path
print(json.loads(Path("/root/VTLA-RL/results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/_launcher/hf_repo.json").read_text())["repo_id"])
PY
)"
    /root/VTLA-RL/RLinf/.venv/bin/python "$maint" watch --repo "$repo_id" >"$launcher/maintenance.log" 2>&1 &
    maint_pid=$!
    stop_maint() { kill "$maint_pid" 2>/dev/null || true; wait "$maint_pid" 2>/dev/null || true; }
    trap stop_maint EXIT
    run_stage() {
      local stage="$1" target="$2" latest resume cfg train_pid train_rc
      latest="$(/root/VTLA-RL/RLinf/.venv/bin/python "$maint" latest)"
      if (( latest >= target )); then
        echo "STAGE_$stage_ALREADY_COMPLETE step=$latest"
        return 0
      fi
      if ! kill -0 "$maint_pid" 2>/dev/null; then
        echo "Checkpoint maintainer exited before Stage $stage" >&2
        cat "$launcher/maintenance.log" >&2 || true
        return 1
      fi
      cfg="2026-12-29-tacimg-vitasoy-cola-tube-pirl/stage$stage"
      resume=null
      if (( latest > 0 )); then
        resume="/root/VTLA-RL/results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/train/2026-12-29-tacimg-vitasoy-cola-tube-pirl/checkpoints/global_step_$latest"
      fi
      echo "RUN_STAGE_$stage resume=$resume target=$target"
      /root/VTLA-RL/RLinf/.venv/bin/python examples/embodiment/train_embodied_agent.py \
        --config-name "$cfg" runner.resume_dir="$resume" runner.logger.log_start_step="$latest" &
      train_pid=$!
      train_rc=0
      while kill -0 "$train_pid" 2>/dev/null; do
        if ! kill -0 "$maint_pid" 2>/dev/null; then
          echo "Checkpoint maintainer exited during Stage $stage" >&2
          cat "$launcher/maintenance.log" >&2 || true
          kill -- -"$train_pid" 2>/dev/null || kill "$train_pid" 2>/dev/null || true
          wait "$train_pid" || true
          return 1
        fi
        sleep 15
      done
      wait "$train_pid" || train_rc=$?
      (( train_rc == 0 )) || { echo "Stage $stage failed with exit=$train_rc" >&2; return "$train_rc"; }
      /root/VTLA-RL/RLinf/.venv/bin/python "$maint" once --repo "$repo_id"
      latest="$(/root/VTLA-RL/RLinf/.venv/bin/python "$maint" latest)"
      (( latest >= target )) || { echo "Stage $stage ended without global_step_$target" >&2; return 1; }
    }
    run_stage 1 200
    run_stage 2 400
    /root/VTLA-RL/RLinf/.venv/bin/python "$maint" once --repo "$repo_id"
    echo "BOTH_STAGES_VERIFIED"
  ' 2>&1 | tee -a "$OUT/_launcher/launcher.log"
rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$rc" >"$OUT/_launcher/last_exit_code"
[[ "$rc" == 0 ]] || die "Training container failed with exit code $rc; inspect $OUT/_launcher"
echo "Training orchestration completed. Record: $REPORT"
