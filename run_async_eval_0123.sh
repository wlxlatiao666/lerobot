#!/bin/bash
# ==============================================================================
# 异步推理评测脚本 V2
# 基于lerobot async-inference架构
# 支持命令行参数配置
# ==============================================================================

# ==============================================================================
# 1. 环境清理
# ==============================================================================
unset PIP_CONSTRAINT || true
unset LD_LIBRARY_PATH || true

# ==============================================================================
# 2. 路径定义
# ==============================================================================
cd /inspire/hdd/global_user/wangkangyu-253108100066/MY_projects/ai_gcs/Final_homework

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

# ==============================================================================
# 3. 默认参数
# ==============================================================================
N_EPISODES=${N_EPISODES:-10}
N_CLIENTS=${N_CLIENTS:-2}
THRESHOLD=${THRESHOLD:-0.0}
DEVICE=${DEVICE:-cuda}
TASK=${TASK:-libero_goal}
SERVER_HOST=${SERVER_HOST:-127.0.0.1}
SERVER_PORT=${SERVER_PORT:-8080}

# ==============================================================================
# 4. 日志功能配置
# ==============================================================================
LOG_DIR="$WORKSPACE/log"
mkdir -p "$LOG_DIR"

# 创建统一的日志会话标识（时间戳）
export LOG_SESSION=$(date +%Y%m%d_%H%M%S)
LOG_SESSION_DIR="$LOG_DIR/log_$LOG_SESSION"
mkdir -p "$LOG_SESSION_DIR"

echo "=========================================================="
echo "🚀 异步推理评测脚本 V2 启动: $(date)"
echo "📄 日志目录: $LOG_SESSION_DIR"
echo "=========================================================="
echo ""
echo "配置参数:"
echo "  - Episode 数量: $N_EPISODES"
echo "  - 客户端数量: $N_CLIENTS"
echo "  - 设备: $DEVICE"
echo "  - 任务: $TASK"
echo "  - 服务器地址: $SERVER_HOST:$SERVER_PORT"
echo ""
echo "=========================================================="

# ==============================================================================
# 5. 定位模型
# ==============================================================================
echo "🔍 定位模型快照..."
SNAPSHOTS="$HF_HOME/models--HuggingFaceVLA--smolvla_libero/snapshots"
MODEL_PATH=$(find "$SNAPSHOTS" -maxdepth 1 -mindepth 1 -type d | head -n 1)

if [ -z "$MODEL_PATH" ]; then
    echo "❌ 错误：找不到 smolvla_libero 模型文件！请运行 setup 脚本下载。"
    exit 1
fi
echo "✅ 模型路径: $MODEL_PATH"

# ==============================================================================
# 6. 清理函数
# ==============================================================================
cleanup() {
    echo ""
    echo "🛑 收到中断信号，正在清理..."

    # 停止监控进程
    if [ -n "$MONITOR_PID" ]; then
        kill $MONITOR_PID 2>/dev/null
        echo "✅ 监控进程已停止"
    fi

    # Python 脚本会自行处理 PolicyServer 的关闭
    echo "✅ 清理完成"
    exit 0
}

# 注册信号处理
trap cleanup SIGINT SIGTERM

# ==============================================================================
# 7. 启动评测
# ==============================================================================
echo "🤖 启动异步推理评测..."

python -m lerobot.async_inference.async_eval_v2.py \
    --n_episodes=$N_EPISODES \
    --n_clients=$N_CLIENTS \
    --chunk_size_threshold=$THRESHOLD \
    --policy.path="$MODEL_PATH" \
    --policy.device=$DEVICE \
    --env.task=$TASK \
    --server.host=$SERVER_HOST \
    --server.port=$SERVER_PORT > /dev/null 2>&1 &

tail -f "$LOG_SESSION_DIR/policy_server_v2.log"
# ==============================================================================
# 8. 清理
# ==============================================================================
if [ -n "$MONITOR_PID" ]; then
    kill $MONITOR_PID 2>/dev/null
    echo "✅ 监控进程已停止"
fi

echo "=========================================================="
echo "✅ 评测完成！"
echo "📄 日志目录: $LOG_SESSION_DIR"
echo "   - PolicyServer: $LOG_SESSION_DIR/policy_server_v2.log"
echo "   - Clients: $LOG_SESSION_DIR/client_*.log"
echo "=========================================================="
