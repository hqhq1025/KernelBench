# Harbor Scenario 2 Parity Runner (Original Benchmark Side)

This branch adds a Scenario 2 original-side harness (`harbor_parity/original_parity_runner.py`) used to verify parity with the Harbor adapter [`harbor-framework/adapters#111`](https://github.com/harbor-framework/adapters/pull/111) across both **KernelBench** (`ScalingIntelligence/KernelBench@423217d`) and **KernelBench-Verified** (`facebookresearch/kernel_bench_verified@3fdf6fe`).

## Design

Upstream KernelBench is a one-shot LLM benchmark without a built-in CLI agent harness. To establish apples-to-apples Scenario 2 parity with Harbor:

1. **Matched Agent Environment**: Runs the exact same pinned Codex CLI (`@openai/codex@0.179.0`), model (`gpt-6.2-sol`, `reasoning_effort=medium`), task instruction, base CUDA image (`docker.io/pytorch/pytorch:2.9.1-cuda13.0-cudnn9-devel`), per-level timeout (60 min for L1/L2, 90 min for L3), and dedicated single GPU (`flock` per GPU UUID) as Harbor.
2. **Direct Upstream Grading**: Grades `/workspace/solution.py` inside a fresh offline (`--network=none`) container calling the pinned upstream evaluator directly (`kernelbench.eval.eval_kernel_against_ref` for `kernelbench`; `kernel_bench_verified/src/eval.py` with hidden inputs + TF32 baseline for `kernelbench-verified`).

## Reproduction

### 1. Generate the fixed 30-task `--split parity` dataset with the Harbor adapter

```bash
cd harbor-adapters/src/kernelbench
uv run kernelbench --variant kernelbench --split parity --output-dir /path/to/datasets/kernelbench
uv run kernelbench --variant kernelbench-verified --split parity --output-dir /path/to/datasets/kernelbench-verified
```

### 2. Build the shared CUDA 13.0 base image and Codex agent image

```bash
# Base image (from any generated task's environment/Dockerfile)
docker build -t kb-base:cuda13 /path/to/datasets/kernelbench/kernelbench-l1-004-matrix-vector-multiplication/environment

# Agent image adding Node.js + pinned Codex CLI 0.179.0
docker build -t kb-orig-parity-codex:cuda13 - <<'EOF'
FROM kb-base:cuda13
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && npm install -g @openai/codex@0.179.0 \
 && rm -rf /var/lib/apt/lists/*
EOF
```

### 3. Run Original-Side Parity (2 runs per variant)

```bash
export OPENAI_API_KEY=...

# KernelBench (Run 1 & Run 2)
for run in 1 2; do
  python3 harbor_parity/original_parity_runner.py \
    --dataset-dir /path/to/datasets/kernelbench \
    --variant kernelbench \
    --model gpt-6.2-sol \
    --reasoning-effort medium \
    --gpu-pool 0,1,2,3 \
    --output-dir ./runs/kb-run${run}
done

# KernelBench-Verified (Run 1 & Run 2)
for run in 1 2; do
  python3 harbor_parity/original_parity_runner.py \
    --dataset-dir /path/to/datasets/kernelbench-verified \
    --variant kernelbench-verified \
    --model gpt-6.2-sol \
    --reasoning-effort medium \
    --gpu-pool 0,1,2,3 \
    --output-dir ./runs/kbv-run${run}
done
```

## Recorded Results (30 tasks × 2 runs/side, NVIDIA H100 80GB HBM3, 0 exceptions)

| Benchmark | Metric | Original (Run 1, Run 2) | Original (mean ± SEM) | Harbor (Run 1, Run 2) | Harbor (mean ± SEM) |
|---|---|---|---|---|---|
| KernelBench | `compiled` | 1.0000, 1.0000 | 1.0000 ± 0.0000 | 1.0000, 1.0000 | 1.0000 ± 0.0000 |
| KernelBench | `correct` | 0.9667, 1.0000 | 0.9833 ± 0.0167 | 0.9667, 0.9667 | 0.9667 ± 0.0000 |
| KernelBench | `fast_1` | 0.9000, 0.9000 | 0.9000 ± 0.0000 | 0.9000, 0.9000 | 0.9000 ± 0.0000 |
| KernelBench-Verified | `compiled` | 1.0000, 1.0000 | 1.0000 ± 0.0000 | 1.0000, 1.0000 | 1.0000 ± 0.0000 |
| KernelBench-Verified | `correct` | 1.0000, 1.0000 | 1.0000 ± 0.0000 | 1.0000, 1.0000 | 1.0000 ± 0.0000 |
| KernelBench-Verified | `fast_1` | 0.9667, 0.9000 | 0.9333 ± 0.0333 | 0.9667, 0.9333 | 0.9500 ± 0.0167 |

Full parity artifacts: <https://huggingface.co/datasets/harborframework/parity-experiments/discussions/401>
