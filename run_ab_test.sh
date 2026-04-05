#!/bin/bash
# Gemma 4 E2B - PLE Ablation A/B Test
# Run from HOST (not toolbox) - the binary needs host glibc

LLAMA_CLI="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin/llama-cli"
MODEL="/home/marcel/Work/amd-strix-halo-toolboxes/models/gemma-4-e2b-it-Q8_0.gguf"
export LD_LIBRARY_PATH="/home/marcel/Work/amd-strix-halo-toolboxes/llama.cpp/build/bin:/opt/rocm/lib"

PROMPTS=(
  "What is the capital of France? Answer in one sentence."
  "Explain quantum entanglement to a 10-year-old in 3 sentences."
  "Write a haiku about artificial intelligence."
  "What are the first 10 prime numbers? List them."
  "Translate 'Hello, how are you?' to French, German, and Japanese."
)

echo "============================================="
echo "  Gemma 4 E2B - PLE Ablation A/B Test"
echo "============================================="
echo ""

for mode in "PLE_ON" "PLE_OFF"; do
  if [ "$mode" == "PLE_OFF" ]; then
    export GEMMA4_DISABLE_PLE=1
    echo ">>> MODE: PLE DISABLED (ablation)"
  else
    unset GEMMA4_DISABLE_PLE
    echo ">>> MODE: PLE ENABLED (normal)"
  fi
  echo "---------------------------------------------"

  for i in "${!PROMPTS[@]}"; do
    prompt="${PROMPTS[$i]}"
    echo ""
    echo "--- Prompt $((i+1)): $prompt"
    echo "--- Response ($mode):"
    $LLAMA_CLI -m "$MODEL" \
      -p "$prompt" \
      -n 100 --temp 0 -ngl 99 \
      --no-display-prompt \
      -no-cnv \
      2>/dev/null
    echo ""
    echo "---"
  done
  echo ""
  echo "============================================="
done
