#!/bin/bash
# Async Inference Evaluation Script V3 - Multi-Task Version
# Based on lerobot async-inference architecture

# 1. Environment cleanup
unset PIP_CONSTRAINT || true
unset LD_LIBRARY_PATH || true

# 2. Environment variables
cd "$(dirname "$0")/.."
export WORKSPACE=$PWD
export CODE_DIR="$WORKSPACE/lerobot"
export LIBERO_SRC="$WORKSPACE/LIBERO"

export HF_HOME="$WORKSPACE/hf_cache/hub"
export HF_HUB_CACHE=$HF_HOME
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTHONPATH="$CODE_DIR/src:$LIBERO_SRC:$PYTHONPATH"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_EGL_DEVICE_ID=0

# 3. Default parameters
N_EPISODES=${N_EPISODES:-10}
N_CLIENTS=${N_CLIENTS:-4}
THRESHOLD=${THRESHOLD:-0.2}
DEVICE=${DEVICE:-cuda}
TASK=${TASK:-libero_goal}
SERVER_HOST=${SERVER_HOST:-127.0.0.1}
SERVER_PORT=${SERVER_PORT:-8080}

# 4. Log configuration
LOG_DIR="$WORKSPACE/log"
mkdir -p "$LOG_DIR"

# Create unified log session ID (timestamp)
export LOG_SESSION=$(date +%Y%m%d_%H%M%S)
LOG_SESSION_DIR="$LOG_DIR/log_v3_$LOG_SESSION"
mkdir -p "$LOG_SESSION_DIR"
export LOG_SESSION_DIR="$LOG_SESSION_DIR"

echo "=========================================================="
echo "🚀 Async Inference Evaluation Script V3 started: $(date)"
echo "📄 Log directory: $LOG_SESSION_DIR"
echo "=========================================================="
echo ""
echo "Configuration parameters:"
echo "  - Episodes per Task: $N_EPISODES"
echo "  - Number of parallel clients: $N_CLIENTS"
echo "  - Device: $DEVICE"
echo "  - Task: $TASK"
echo "  - Server address: $SERVER_HOST:$SERVER_PORT"
echo ""
echo "=========================================================="

# 5. Auto-replace env_wrapper.py for libero tasks
if [[ "$TASK" == *"libero"* ]]; then
    SOURCE_FILE="$CODE_DIR/src/lerobot/async_inference/env_wrapper.py"
    TARGET_FILE="$LIBERO_SRC/libero/libero/envs/env_wrapper.py"
    
    if [ -f "$SOURCE_FILE" ] && [ -f "$TARGET_FILE" ]; then
        echo "🔄 Replacing env_wrapper.py for libero task..."
        cp "$SOURCE_FILE" "$TARGET_FILE"
        echo "✅ Replaced: $TARGET_FILE"
    elif [ ! -f "$SOURCE_FILE" ]; then
        echo "⚠️  Warning: Source file not found: $SOURCE_FILE"
    elif [ ! -f "$TARGET_FILE" ]; then
        echo "⚠️  Warning: Target file not found: $TARGET_FILE"
    fi
fi

# 6. Locate model
echo "🔍 Locating model snapshot..."
SNAPSHOTS="$HF_HOME/models--HuggingFaceVLA--smolvla_libero/snapshots"
MODEL_PATH=$(find "$SNAPSHOTS" -maxdepth 1 -mindepth 1 -type d | head -n 1)

if [ -z "$MODEL_PATH" ]; then
    echo "❌ Error: smolvla_libero model files not found! Please run setup script to download."
    exit 1
fi
echo "✅ Model path: $MODEL_PATH"

# 7. Cleanup function
cleanup() {
    echo ""
    echo "🛑 Interrupt signal received, cleaning up..."
    echo "✅ Cleanup completed"
    exit 0
}

# Register signal handlers
trap cleanup SIGINT SIGTERM

# 8. Start evaluation
echo "🤖 Starting async inference evaluation (multi-task version)..."

python -m lerobot.async_inference.async_eval_v3 \
    --n_episodes=$N_EPISODES \
    --n_clients=$N_CLIENTS \
    --chunk_size_threshold=$THRESHOLD \
    --policy.path="$MODEL_PATH" \
    --policy.device=$DEVICE \
    --env.task=$TASK \
    --server.host=$SERVER_HOST \
    --server.port=$SERVER_PORT

# 9. Completion message
echo "=========================================================="
echo "✅ Evaluation completed!"
echo "📄 Log directory: $LOG_SESSION_DIR"
echo "   - PolicyServer: $LOG_SESSION_DIR/policy_server_v2_*.log"
echo "   - Clients: $LOG_SESSION_DIR/client_*.log"
echo "=========================================================="