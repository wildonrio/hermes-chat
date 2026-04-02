#!/bin/bash
# Export fine-tuned model to Ollama as hermes-qwen3-8b
#
# Steps:
# 1. Fuse LoRA adapters with base model
# 2. Create Ollama Modelfile
# 3. Import into Ollama

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$HOME/hermes-finetune"
BASE_MODEL="$SCRIPT_DIR/base-model"
ADAPTER_PATH="$SCRIPT_DIR/adapters"
FUSED_MODEL="$SCRIPT_DIR/fused-model"

echo "=============================================="
echo "Export Fine-Tuned Model to Ollama"
echo "=============================================="

# Activate venv
source "$VENV/bin/activate"

# Step 1: Fuse LoRA adapters
echo ""
echo "Step 1: Fusing LoRA adapters with base model..."
if [ ! -d "$ADAPTER_PATH" ] || [ -z "$(ls -A "$ADAPTER_PATH" 2>/dev/null)" ]; then
    echo "ERROR: No adapters found at $ADAPTER_PATH"
    echo "Run training first: mlx_lm.lora --config lora_config.yaml"
    exit 1
fi

python3 -m mlx_lm.fuse \
    --model "$BASE_MODEL" \
    --adapter-path "$ADAPTER_PATH" \
    --save-path "$FUSED_MODEL"

echo "  Fused model saved to: $FUSED_MODEL"

# Step 2: Create Modelfile
MODELFILE="$SCRIPT_DIR/Modelfile"
cat > "$MODELFILE" << 'MODELFILE_EOF'
FROM ./fused-model

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"

SYSTEM """You are Hermes, a corporate computer-use agent for macOS. You have real tools that ACTUALLY EXECUTE on the user's machine. When you call a tool, it runs for real.

IMPORTANT: Use the provided tools to complete tasks. Do NOT describe what you would do — actually call the tools. Each tool call executes immediately and you get the real result back.

Be concise. Call tools, read results, continue until the task is done."""
MODELFILE_EOF

echo ""
echo "Step 2: Modelfile created at $MODELFILE"

# Step 3: Import to Ollama
echo ""
echo "Step 3: Importing to Ollama as hermes-qwen3-8b..."
cd "$SCRIPT_DIR"
ollama create hermes-qwen3-8b -f Modelfile

echo ""
echo "=============================================="
echo "DONE!"
echo "=============================================="
echo ""
echo "Model available as: hermes-qwen3-8b"
echo "Test: ollama run hermes-qwen3-8b 'Hello'"
echo ""
echo "Update hermes-chat.html FLEET_TIERS to:"
echo "  const FLEET_TIERS = ['hermes-qwen3-8b', 'qwen3:14b', 'qwen3.5:27b'];"
