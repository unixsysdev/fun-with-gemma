#!/bin/bash
# PLE layer-skip ablation battery
export LD_LIBRARY_PATH="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin:/opt/rocm/lib"
CLI="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin/llama-cli"
MODEL="/home/marcel/Work/amd-strix-halo-toolboxes/models/gemma-4-e2b-it-Q8_0.gguf"
PROMPT="What is the capital of France? Answer in one sentence."
OUT="/home/marcel/Work/gemma4-tests/results.txt"

run_test() {
    local label="$1"
    local layers="$2"
    echo "=== $label (skip: $layers) ===" | tee -a "$OUT"
    # pipe prompt via stdin, close stdin so it exits after one response
    echo "$PROMPT" | GEMMA4_PLE_SKIP_LAYER="$layers" timeout 30 $CLI -m "$MODEL" \
        -n 100 --temp 0 -ngl 99 2>&1 | grep -E '(^\[|t/s|^>|thinking|Paris|Busan|channel|^\s*$)' -i | head -20 | tee -a "$OUT"
    echo "" | tee -a "$OUT"
}

echo "PLE Skip Ablation Battery - $(date)" | tee "$OUT"
echo "" | tee -a "$OUT"

# --- 2 layers from each region ---
run_test "2x BEGIN"   "0,1"
run_test "2x MIDDLE"  "13,14"
run_test "2x END"     "26,27"

# --- 3 layers from each region ---
run_test "3x BEGIN"   "0,1,2"
run_test "3x MIDDLE"  "13,14,15"
run_test "3x END"     "25,26,27"

# --- Cross-region: 1 from each ---
run_test "1+1+1 (begin+mid+end)" "0,14,27"

# --- Cross-region: 2 from each ---
run_test "2+2+2 (6 total)" "0,1,13,14,26,27"

# --- Cross-region: 3 from each ---
run_test "3+3+3 (9 total)" "0,1,2,13,14,15,25,26,27"

echo "" | tee -a "$OUT"
echo "=== DONE ===" | tee -a "$OUT"
