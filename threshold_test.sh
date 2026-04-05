#!/bin/bash
# PLE threshold deep-dive: 13 vs 14 layers skipped, 10 diverse prompts
export LD_LIBRARY_PATH="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin:/opt/rocm/lib"
CLI="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin/llama-cli"
MODEL="/home/marcel/Work/amd-strix-halo-toolboxes/models/gemma-4-e2b-it-Q8_0.gguf"
OUT="/home/marcel/Work/gemma4-tests/threshold_results.txt"

SKIP_13="0,1,2,3,4,12,13,14,15,24,25,26,27"
SKIP_14="0,1,2,3,4,11,12,13,14,24,25,26,27"

PROMPTS=(
  "What is the capital of France? Answer in one sentence."
  "List the first 5 prime numbers."
  "Translate 'Good morning' to Spanish, French, and German."
  "What is 17 * 23?"
  "Write a Python function that returns the factorial of a number."
  "Who painted the Mona Lisa? One sentence."
  "What is the chemical formula for water?"
  "Write a bash one-liner that counts the number of lines in a file called data.txt"
  "Explain why the sky is blue in 2 sentences."
  "Write a Python function that checks if a string is a palindrome."
)

run_config() {
    local label="$1"
    local skip="$2"
    echo "=============================================" | tee -a "$OUT"
    echo "CONFIG: $label (skip=$skip)" | tee -a "$OUT"
    echo "=============================================" | tee -a "$OUT"
    
    for i in "${!PROMPTS[@]}"; do
        prompt="${PROMPTS[$i]}"
        echo "" | tee -a "$OUT"
        echo "--- Prompt $((i+1)): $prompt" | tee -a "$OUT"
        echo "--- Response:" | tee -a "$OUT"
        result=$(echo "$prompt" | GEMMA4_PLE_SKIP_LAYER="$skip" timeout 30 $CLI -m "$MODEL" \
            -n 200 --temp 0 -ngl 99 2>&1 | sed -n '/^>/,$ p' | head -30)
        echo "$result" | tee -a "$OUT"
        echo "" | tee -a "$OUT"
    done
}

echo "PLE Threshold Deep-Dive - $(date)" | tee "$OUT"
echo "" | tee -a "$OUT"

run_config "13 layers skipped (46%)" "$SKIP_13"
run_config "14 layers skipped (50%)" "$SKIP_14"

echo "" | tee -a "$OUT"
echo "=== DONE ===" | tee -a "$OUT"
