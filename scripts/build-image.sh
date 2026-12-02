#!/usr/bin/env bash
#
# 一键构建「前端 + 后端 + nginx」单镜像。
#
# 镜像内容（一个容器对外只暴露 80）：
#   - 前端：Vue/Vite 构建出的 dist，由 nginx 托管
#   - 后端：FastAPI + numpy 策略网，uvicorn 只听 127.0.0.1:8000
#   - nginx：托管静态页，并把 /api/ 反代到 uvicorn
#
# 用法（在 WSL / Linux 里执行，Windows 下用同目录的 build-image.cmd 转进来）：
#   ./scripts/build-image.sh                     # tag 用 git 短哈希
#   ./scripts/build-image.sh -t v1.2.0           # 指定 tag
#   ./scripts/build-image.sh -p docker.m.daocloud.io/library/   # 走国内基础镜像源
#   ./scripts/build-image.sh -n https://registry.npmmirror.com  # 前端依赖走国内 npm 源
#   ./scripts/build-image.sh --no-cache          # 不用缓存全量重建
#   ./scripts/build-image.sh --save              # 另外导出 tar.gz，便于 scp 到服务器
#   ./scripts/build-image.sh --run               # 构建完直接起容器（会替换同名容器）
#
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

IMAGE="${IMAGE:-poker-fastrun}"
TAG=""
BASE_PREFIX="${BASE_PREFIX:-}"
NPM_REGISTRY="${NPM_REGISTRY:-}"
NO_CACHE=0
DO_SAVE=0
SAVE_PATH=""
DO_RUN=0
PORT="${PORT:-9551}"

die() { echo "[build] 错误：$*" >&2; exit 1; }
info() { echo "[build] $*"; }

usage() {
    # 只打印文件头部的注释块，遇到第一行非注释就停
    awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "${BASH_SOURCE[0]}"
    exit 0
}

while [ $# -gt 0 ]; do
    case "$1" in
        -t|--tag)        TAG="${2:?--tag 需要一个值}"; shift 2 ;;
        -i|--image)      IMAGE="${2:?--image 需要一个值}"; shift 2 ;;
        -p|--prefix)     BASE_PREFIX="${2:?--prefix 需要一个值}"; shift 2 ;;
        -n|--npm-registry) NPM_REGISTRY="${2:?--npm-registry 需要一个值}"; shift 2 ;;
        --no-cache)      NO_CACHE=1; shift ;;
        --save)          DO_SAVE=1
                         if [ $# -ge 2 ] && [ "${2#-}" = "$2" ]; then SAVE_PATH="$2"; shift; fi
                         shift ;;
        --run)           DO_RUN=1; shift ;;
        --port)          PORT="${2:?--port 需要一个值}"; shift 2 ;;
        -h|--help)       usage ;;
        *)               die "未知参数：$1（用 -h 看用法）" ;;
    esac
done

# ---------------- 前置检查 ----------------
command -v docker >/dev/null 2>&1 || die "找不到 docker，请在 WSL / Linux 里执行本脚本"
docker info >/dev/null 2>&1 || die "docker 守护进程没起来（WSL 里可试：sudo service docker start）"

[ -f "$ROOT/Dockerfile" ] || die "缺少 $ROOT/Dockerfile"
[ -f "$ROOT/front/package.json" ] || die "缺少 front/package.json"
[ -f "$ROOT/models/policy_v4.npz" ] || die "缺少 models/policy_v4.npz（运行期权重，先跑 tools/export_npz.py）"
[ -f "$ROOT/deploy/nginx.conf" ] || die "缺少 deploy/nginx.conf"
[ -f "$ROOT/deploy/start.sh" ] || die "缺少 deploy/start.sh"

if [ -z "$TAG" ]; then
    TAG=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d-%H%M)
fi

REVISION=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)

# ---------------- 构建 ----------------
BUILD_ARGS=()
[ "$NO_CACHE" -eq 1 ] && BUILD_ARGS+=(--no-cache)
[ -n "$BASE_PREFIX" ] && BUILD_ARGS+=(--build-arg "BASE_PREFIX=$BASE_PREFIX")
[ -n "$NPM_REGISTRY" ] && BUILD_ARGS+=(--build-arg "NPM_REGISTRY=$NPM_REGISTRY")

info "镜像：$IMAGE:$TAG（同时打 $IMAGE:latest）"
info "源码：$ROOT  版本：$REVISION"
[ -n "$BASE_PREFIX" ] && info "基础镜像源：$BASE_PREFIX"
[ -n "$NPM_REGISTRY" ] && info "npm 源：$NPM_REGISTRY"
info "开始构建，前端依赖安装 + vite 构建都在容器内完成，首次会比较慢……"

docker build \
    ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"} \
    --label "org.opencontainers.image.revision=$REVISION" \
    --label "org.opencontainers.image.title=$IMAGE" \
    -f "$ROOT/Dockerfile" \
    -t "$IMAGE:$TAG" \
    -t "$IMAGE:latest" \
    "$ROOT"

SIZE=$(docker image inspect "$IMAGE:$TAG" --format '{{.Size}}' 2>/dev/null || echo 0)
info "构建完成：$IMAGE:$TAG  体积 $(awk -v s="$SIZE" 'BEGIN{printf "%.0f MB", s/1024/1024}')"

# ---------------- 可选：导出镜像包 ----------------
if [ "$DO_SAVE" -eq 1 ]; then
    [ -n "$SAVE_PATH" ] || SAVE_PATH="$ROOT/$IMAGE-$TAG.tar.gz"
    mkdir -p "$(dirname "$SAVE_PATH")"
    info "导出镜像到 $SAVE_PATH ……"
    docker save "$IMAGE:$TAG" | gzip -1 > "$SAVE_PATH"
    info "已导出：$(ls -lh "$SAVE_PATH" | awk '{print $5}')"
    info "服务器上加载：docker load -i $(basename "$SAVE_PATH")"
fi

# ---------------- 可选：直接起容器 ----------------
if [ "$DO_RUN" -eq 1 ]; then
    info "启动容器 $IMAGE（端口 $PORT -> 80）"
    docker rm -f "$IMAGE" >/dev/null 2>&1 || true
    docker run -d \
        -p "$PORT:80" \
        --restart unless-stopped \
        --name "$IMAGE" \
        "$IMAGE:$TAG"
    info "已启动，等后端加载模型……"
    for _ in $(seq 1 60); do
        if curl -fsS "http://127.0.0.1:$PORT/api/models" >/dev/null 2>&1; then
            info "健康检查通过：http://localhost:$PORT"
            exit 0
        fi
        sleep 2
    done
    docker logs --tail 40 "$IMAGE" || true
    die "120 秒内没起来，看上面的容器日志"
fi

info "手动起容器：docker run -d -p $PORT:80 --restart unless-stopped --name $IMAGE $IMAGE:$TAG"
