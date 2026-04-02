#!/bin/bash
# Full LoRA fine-tuning pipeline for Hermes
#
# Usage: ./run_pipeline.sh [step]
# Steps: all, download, traces, public, build, train, eval, export
#
# Prerequisites:
# - Ollama running with gemma4:26b pulled
# - Tool server at localhost:9999 (for trace capture)
# - Venv at ~/hermes-finetune with mlx-lm, datasets, huggingface_hub

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$HOME/hermes-finetune"
STEP="${1:-all}"
OLLAMA="http://localhost:11434"

# Activate venv
source "$VENV/bin/activate"
cd "$SCRIPT_DIR"

echo "=============================================="
echo "Hermes LoRA Fine-Tuning Pipeline"
echo "=============================================="
echo "Step: $STEP"
echo "Working dir: $SCRIPT_DIR"
echo ""

# Unload all Ollama models to free RAM
ollama_unload_all() {
    echo ">>> Unloading all Ollama models to free RAM..."
    local models
    models=$(curl -s "$OLLAMA/api/ps" 2>/dev/null | python3 -c "
import json, sys
try:
    data = json.load(sys.stdin)
    for m in data.get('models', []):
        print(m.get('name', ''))
except: pass
" 2>/dev/null)
    for m in $models; do
        if [ -n "$m" ]; then
            curl -s "$OLLAMA/api/generate" -d "{\"model\":\"$m\",\"keep_alive\":0}" > /dev/null 2>&1
            echo "    Unloaded: $m"
        fi
    done
}

run_step() {
    local name="$1"
    local cmd="$2"
    echo ""
    echo ">>> STEP: $name"
    echo ">>> CMD:  $cmd"
    echo "----------------------------------------------"
    eval "$cmd"
    echo ""
    echo ">>> $name DONE"
    echo "=============================================="
}

# Always start clean — free any models sitting in RAM
ollama_unload_all

# Step 1: Download base model (no Ollama needed)
if [[ "$STEP" == "all" || "$STEP" == "download" ]]; then
    run_step "Download base model" "python3 download_base_model.py"
fi

# Step 2: Capture teacher traces (loads gemma4:26b, unloads when done)
if [[ "$STEP" == "all" || "$STEP" == "traces" ]]; then
    run_step "Capture teacher traces" "python3 capture_traces.py"
    # capture_traces.py already unloads, but belt-and-suspenders
    ollama_unload_all
fi

# Step 3: Download & convert public datasets (no Ollama needed)
if [[ "$STEP" == "all" || "$STEP" == "public" ]]; then
    run_step "Prepare public datasets" "python3 prepare_public_data.py"
fi

# Step 4: Build combined dataset (no Ollama needed)
if [[ "$STEP" == "all" || "$STEP" == "build" ]]; then
    run_step "Build training dataset" "python3 build_dataset.py"
fi

# Step 5: LoRA training (uses MLX, no Ollama — make sure RAM is free)
if [[ "$STEP" == "all" || "$STEP" == "train" ]]; then
    ollama_unload_all
    run_step "LoRA training" "python3 -m mlx_lm.lora --config lora_config.yaml"
fi

# Step 6: Evaluate (loads models one at a time, unloads between)
if [[ "$STEP" == "all" || "$STEP" == "eval" ]]; then
    run_step "Evaluate models" "python3 evaluate.py qwen3:8b"
fi

# Step 7: Export to Ollama
if [[ "$STEP" == "all" || "$STEP" == "export" ]]; then
    ollama_unload_all
    run_step "Export to Ollama" "bash export_to_ollama.sh"
fi

# Final cleanup — leave RAM clean
ollama_unload_all

echo ""
echo "Pipeline complete! All models unloaded."
echo ""
echo "Next steps:"
echo "  1. Run evaluate.py with both models: python3 evaluate.py qwen3:8b hermes-qwen3-8b"
echo "  2. Update FLEET_TIERS in hermes-chat.html"
echo "  3. Test through Chrome with the tool server running"
