#!/usr/bin/env bash
# Stability audit — runs a fixed prompt through each available local model,
# captures whether it loads, whether output is coherent, and the throughput.
#
# Why this exists: Irfan asked for stability before more optimization. This
# is the dashboard. Re-run after any change touching an arch path.
set -u

INX=./target/release/inx
PROMPT="The capital of France is"
PREDICT=8
CTX=512

RESULT_FILE=/tmp/inx-stability.tsv
echo -e "ARCH\tMODEL\tLOAD\tOUTPUT_COHERENT\tTOK_PER_SEC\tNOTES" > "$RESULT_FILE"

run_one() {
    local arch=$1
    local model=$2
    local extra_flags=$3

    if [ ! -f "$model" ]; then
        echo -e "$arch\t$(basename $model)\tMISSING\t-\t-\tfile not found" >> "$RESULT_FILE"
        return
    fi

    echo "=== $arch ($(basename $model)) ==="
    local out
    # CPU-MoE paths need INFERNIX_CPU_MOE_COMPUTE=1 — set it unconditionally
    # since the env var is harmless for non-MoE paths.
    out=$(echo "$PROMPT" | INFERNIX_CPU_MOE_COMPUTE=1 INFERNIX_KERNEL_QUIET=1 timeout 90 "$INX" run $extra_flags "$model" -c $CTX --n-predict $PREDICT 2>&1 || true)

    # Parse signals
    local load="FAIL"
    local coherent="UNKNOWN"
    local tps="0"
    local note=""

    if echo "$out" | grep -q "Backend error\|Aborted\|Segmentation"; then
        note=$(echo "$out" | grep -E "Backend error|Aborted|Segmentation" | head -1 | cut -c1-80)
    elif echo "$out" | grep -q "Error:"; then
        note=$(echo "$out" | grep "Error:" | head -1 | cut -c1-80)
    fi

    if echo "$out" | grep -q "tokens in"; then
        load="OK"
        tps=$(echo "$out" | grep -oE '[0-9]+\.[0-9]+ tok/s' | head -1 | grep -oE '[0-9]+\.[0-9]+')
        # Coherence: paris OR london OR france OR capital → considered ON-topic.
        # If the model picks PAD/special tokens repeatedly, that's incoherent.
        local response
        response=$(echo "$out" | sed -n '/^>>>/,/tokens in/p' | head -10)
        local n_pad
        n_pad=$(echo "$response" | grep -oE 'PAD|<\|im_end\|>|<\|endoftext\|>' | wc -l)
        local n_words
        n_words=$(echo "$response" | grep -oE '[A-Za-z]+' | sort -u | wc -l)
        if echo "$response" | grep -qiE "paris|france|capital|french"; then
            coherent="YES"
        elif [ "$n_pad" -ge 8 ]; then
            coherent="NO"
        elif [ "$n_words" -ge 4 ]; then
            coherent="MAYBE"
        else
            coherent="NO"
        fi
    fi

    echo -e "$arch\t$(basename $model)\t$load\t$coherent\t$tps\t$note" >> "$RESULT_FILE"
}

# Dense models
run_one "qwen2"        /home/irfan/.infernix/models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf  ""
run_one "llama"        /home/irfan/.infernix/models/TheBloke__TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q2_K.gguf  ""

# MoE models
run_one "olmoe-gpu"    /home/irfan/.infernix/models/olmoe-1b-7b/olmoe-1b-7b-instruct-q4_k_m.gguf  ""
run_one "olmoe-cpu"    /home/irfan/.infernix/models/olmoe-1b-7b/olmoe-1b-7b-instruct-q4_k_m.gguf  "--cpu-moe-f"

# Hybrid SSM
run_one "falcon-h1"    /home/irfan/.infernix/models/falcon-h1-0.5b/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf  ""

echo ""
echo "================ STABILITY MATRIX ================"
column -t -s $'\t' "$RESULT_FILE"
echo ""
echo "Raw results: $RESULT_FILE"
