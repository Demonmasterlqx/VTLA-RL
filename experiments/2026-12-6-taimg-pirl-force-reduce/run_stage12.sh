#!/usr/bin/env bash
# Host entrypoint for the fixed eight-GPU container run.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/../.." && pwd)"
EXPERIMENT=2026-12-6-taimg-pirl-force-reduce
OUT="$WORKSPACE/results/$EXPERIMENT"
VERSION=0.11.2
IMAGE="ccr.ccs.tencentyun.com/vtla/vtla:$VERSION"
CONTAINER="tacimg-pirl-force-reduce-$$"
MODE="${1:---dry-run}"
die() { echo "ERROR: $*" >&2; exit 1; }
EXTEND_ARGS=()
if [[ $# == 2 && "$2" == --extend-to-6200 ]]; then
  EXTEND_ARGS=(--extend-to-6200)
elif [[ $# -gt 1 ]]; then
  die 'Use one mode, optionally followed by --extend-to-6200'
fi
case "$MODE" in
  --dry-run)
    echo 'Docker 0.11.2; TacImage no-state; gradient_checkpointing=enabled.'
    echo 'actor/rollout/env: 0-7; 128 envs (64/task); micro48 x world8 = global384.'
    echo 'Stage1 0->200; Stage2 200->2200; SwanLab + TensorBoard; save10/export100.'
    if [[ ${#EXTEND_ARGS[@]} == 1 ]]; then
      echo 'Continuation: 2200->6200 (4,000 more rounds); original SwanLab run required.'
    fi
    echo 'Retention: two full non-hundreds + two full hundreds; older hundreds export-only.'
    echo 'Set HF_REPO_ID to an existing HF model repo; use --check, then --run in tmux.'
    exit 0 ;;
  --check|--run|--maintain) ;;
  *) die 'Use --dry-run, --check, --run or --maintain' ;;
esac
if [[ "$MODE" == --run ]]; then
  [[ -n "${TMUX:-}" ]] || die 'Run inside a named tmux session'
fi
mkdir -p "$OUT/_launcher" "$OUT/runtime/tmp" "$WORKSPACE/Record/experiments"
exec 9>"$OUT/_launcher/launcher.lock"
flock -n 9 || die 'This experiment already has a launcher'

ENV_FILE="${TABERO_ENV_FILE:-$WORKSPACE/.env}"
[[ -f "$ENV_FILE" ]] || die "Missing $ENV_FILE"
set -a
# Source only credential/network assignments: the shared .env also has interactive commands.
source <(sed -n -E '/^[[:space:]]*(export[[:space:]]+)?(HF_TOKEN|SWANLAB_API_KEY|HF_REPO_ID|SWANLAB_WORKSPACE|HTTP_PROXY|HTTPS_PROXY|NO_PROXY|http_proxy|https_proxy|no_proxy)=/p' "$ENV_FILE")
set +a
if [[ "$MODE" != --check ]]; then
  : "${HF_TOKEN:?Set HF_TOKEN in .env}"
  : "${HF_REPO_ID:?Set HF_REPO_ID to an existing model repository for exported bundles}"
fi
if [[ "$MODE" == --run ]]; then
  : "${SWANLAB_API_KEY:?Set SWANLAB_API_KEY in .env}"
  : "${SWANLAB_WORKSPACE:?Set SWANLAB_WORKSPACE to your SwanLab user or team}"
fi
IMAGE_VERSION="$(docker image inspect "$IMAGE" --format '{{index .Config.Labels "org.vtla.version"}}')"
[[ "$IMAGE_VERSION" == "$VERSION" ]] || die "Expected image version $VERSION, got $IMAGE_VERSION"
if [[ -f "$OUT/_launcher/run_image_version" ]]; then
  [[ "$(cat "$OUT/_launcher/run_image_version")" == "$VERSION" ]] || die 'Existing run belongs to another image version'
fi
if [[ "$MODE" == --run ]]; then
  printf '%s\n' "$VERSION" > "$OUT/_launcher/run_image_version"
fi

GPU_ARGS=()
if [[ "$MODE" != --maintain ]]; then
  if [[ -n "${TACIMG_GPU_UUIDS:-}" ]]; then
    IFS=, read -r -a gpu_ids <<< "$TACIMG_GPU_UUIDS"
    [[ ${#gpu_ids[@]} == 8 ]] || die 'TACIMG_GPU_UUIDS must contain exactly eight GPU UUIDs'
    GPU_ARGS=(--gpus "\"device=$TACIMG_GPU_UUIDS\"")
  else
    GPU_ARGS=(--gpus all)
  fi
fi
cleanup() { docker stop --time 30 "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
set +e
docker run --rm --init --name "$CONTAINER" "${GPU_ARGS[@]}" --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ALLOW_ROOT=1 -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_TOKEN -e HF_REPO_ID -e SWANLAB_API_KEY -e SWANLAB_WORKSPACE \
  -e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY -e http_proxy -e https_proxy -e no_proxy \
  -e "TACIMG_RUN_DIR=/root/VTLA-RL/results/$EXPERIMENT" \
  -v "$WORKSPACE/models:/root/VTLA-RL/models:ro" \
  -v "$OUT:/root/VTLA-RL/results/$EXPERIMENT" \
  -v "$WORKSPACE/Record:/root/VTLA-RL/Record" \
  -v "$OUT/runtime/tmp:/tmp" \
  --entrypoint bash "$IMAGE" -lc '
    set -euo pipefail
    source /root/VTLA-RL/docker/env_setup/rlinf.sh
    export PYTHONPATH="$ROOT/T2-VLA/src:$ROOT/Tabero_X:$PYTHONPATH"
    tools="$ROOT/experiments/2026-12-6-taimg-pirl-force-reduce/tools"
    mode="$1"
    shift
    if [[ "$mode" == --maintain ]]; then
      exec python "$tools/checkpoints.py" once --repo "$HF_REPO_ID"
    fi
    python "$tools/preflight.py" "$@"
    [[ "$mode" != --check ]] || exit 0
    exec python "$tools/run.py" "$@"
  ' bash "$MODE" "${EXTEND_ARGS[@]}" 2>&1 | tee -a "$OUT/_launcher/launcher.log"
rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$rc" > "$OUT/_launcher/last_exit_code"
exit "$rc"
