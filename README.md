# RSI: On-Policy Self-Distillation (OPSD) on math12k

This repo trains Qwen3 models with on-policy self-distillation (OPSD) using a modified copy of
[verl](third_party/verl) and evaluates them on math benchmarks with vLLM.

In OPSD the model is both student and teacher. The student answers a problem; the teacher is the
same model with the final answer added to its prompt. The student is trained to match the teacher's
next-token distribution on the student's own rollouts.

## 1. Training environment

Requirements: Linux, NVIDIA GPUs (tested on H100, driver 580), CUDA 12.x toolkit, Python 3.12.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements_train.txt
uv pip install flash-attn==2.8.3 --no-build-isolation   # needs torch installed first
uv pip install -e third_party/verl --no-deps             # the vendored, modified verl
```

Use the verl in `third_party/verl`, not the PyPI or upstream one. This copy changes
`verl/trainer/ppo/core_algos.py`, `verl/workers/actor/dp_actor.py` and
`verl/workers/config/actor.py`, and adds `verl/trainer/ppo/flow_credit.py`.
[`_run_verl.sh`](train_scripts/opsd/_run_verl.sh) puts `third_party/verl` first on `PYTHONPATH`,
so this copy runs even if another verl is installed.

Then point the training scripts at your environment. Every `train_scripts/*/run_*.sh` contains

```bash
source /data/home/cuong/RLCSD/.venv/bin/activate
```

Change that line to your venv. If your CUDA toolkit is not at `/usr/local/cuda-12.6` or
`/usr/local/cuda`, set `CUDA_HOME` before launching.

Logging: runs log to the console, TensorBoard and a file in the run directory. To also log to
SwanLab, set `use_swanlab: true` in the config and export `SWANLAB_API_KEY`.

## 2. Data

Training reads two verl parquet files, both included in the repo:

| File | Content |
|---|---|
| `data/verl/math12k/train.parquet` | 12k MATH training problems with final answers |
| `data/verl/math500/val.parquet` | MATH-500, used for validation during training |

They were built from the math12k JSON files (not in the repo) by `prepare_math12k.py` in the RLCSD
repo. You only need this to rebuild them:

```bash
cd ../RLCSD
python scripts/prepare_math12k.py \
    --train ../RSI/data/math12k_train.json --val ../RSI/data/math12k_test.json \
    --out ../RSI/data/verl
```

The math12k problems have no worked solutions, so the teacher's hint is the final answer only
(`privileged_text_mode: answer_only`).

Evaluation data is already in the repo under `eval/data/<benchmark>/test.jsonl`.

## 3. Training

Each script wraps [`train_scripts/opsd/_run_verl.sh`](train_scripts/opsd/_run_verl.sh), which reads
a YAML config from [`configs/opsd/`](configs/opsd) and launches verl. Extra `key=value` arguments
after the script name override config values.

| Model | GPUs | Config |
|---|---|---|
| Qwen3-0.6B | 1 | `configs/opsd/qwen3_0_6b_opsd.yaml` |
| Qwen3-1.7B | 1 | `configs/opsd/qwen3_1_7b_opsd.yaml` |
| Qwen3-4B | 1, parameter and optimizer offload to CPU | `configs/opsd/qwen3_4b_opsd.yaml` |
| Qwen3-8B | 1, parameter and optimizer offload to CPU | `configs/opsd/qwen3_8b_opsd.yaml` |

```bash
# Baseline OPSD (forward KL on all tokens)
GPU=0 bash train_scripts/opsd/run_qwen3_4b_opsd.sh

# Override any config value on the command line
GPU=0 bash train_scripts/opsd/run_qwen3_4b_opsd.sh num_epochs=1 save_steps=50
```

Every model trains on one GPU, chosen with `GPU` (default 0 for 4B and 8B, 3 for 0.6B and 1.7B).
The batch size does not depend on the number of GPUs, so all model sizes take the same number of steps.

### Variants

| Folder | What changes | Options |
|---|---|---|
| [`opsd/`](train_scripts/opsd) | Baseline: forward KL, KL(teacher ‖ student), on all tokens | `top_k_distill` |
| [`opsd_rkl/`](train_scripts/opsd_rkl) | Reverse KL, KL(student ‖ teacher) | `divergence=reverse` |
| [`opsd_entsel/`](train_scripts/opsd_entsel) | Train only on the 50% highest- or lowest-entropy tokens of each response | `entropy_select=high\|low`, `entropy_select_ratio=0.5`, `entropy_select_source` |
| [`opsd_klsel/`](train_scripts/opsd_klsel) | Train only on the tokens with the highest or lowest teacher–student divergence | `kl_select=high\|low`, `kl_select_ratio` |
| [`opsd_traceflow/`](train_scripts/opsd_traceflow) | Weights each token's loss by attention flow from the question to the `\boxed{}` answer (0.6B only) | suffix `_flow` |

Entropy selection combined with the two divergences, for 4B and 8B:

| | Forward KL | Reverse KL |
|---|---|---|
| High entropy | `opsd_entsel/run_qwen3_{4b,8b}_opsd_hient.sh` | `opsd_rkl/run_qwen3_{4b,8b}_opsd_hient_rkl.sh` |
| Low entropy | `opsd_entsel/run_qwen3_{4b,8b}_opsd_loent.sh` | `opsd_rkl/run_qwen3_{4b,8b}_opsd_loent_rkl.sh` |

```bash
GPU=0 bash train_scripts/opsd_rkl/run_qwen3_8b_opsd_loent_rkl.sh
```

`entropy_select` and `kl_select` cannot be used together. `divergence=reverse` needs `beta: 0.0`
or `1.0` in the config.

### Outputs

Runs are written to `outputs/math12k/<Model>/<experiment>/<timestamp>/`. The experiment name gets a
suffix from the options, for example `opsd_hient50`, `opsd_loent50_rkl`.
Checkpoints are saved every `save_steps` steps as `global_step_<N>/actor/` in FSDP format.

## 4. Evaluation

### Evaluation environment

[`eval/eval.sh`](eval/eval.sh) runs vLLM in its own Python environment, given by `EVAL_PYTHON`
(default `/home/cuong/miniconda3/envs/llama311/bin/python`). That environment has vLLM 0.23.0,
torch 2.11 and transformers 5.6. Any environment with `vllm`, `transformers` and `math-verify`
should work; set it with

```bash
export EVAL_PYTHON=/path/to/python
```

### Convert checkpoints

verl saves FSDP shards. Convert a checkpoint to a Hugging Face model before evaluating it, using
the training environment:

```bash
cd third_party/verl
python -m verl.model_merger merge --backend fsdp \
    --local_dir <run_dir>/global_step_<N>/actor \
    --target_dir <run_dir>/global_step_<N>/actor/huggingface
```

### Run benchmarks

```bash
bash eval/eval.sh <MODEL_PATH> [DATA_NAMES] [GPUS] [PRECISION] [OUTPUT_DIR] [GPU_MEM] [K_VALUES]

# Example: base model on MATH, AIME and AMC
bash eval/eval.sh Qwen/Qwen3-4B math,aime,amc 0 bf16
```

| Argument | Default | Notes |
|---|---|---|
| `MODEL_PATH` | `Qwen/Qwen3-0.6B` | Hugging Face id or a converted checkpoint directory |
| `DATA_NAMES` | `math,aime,amc,minerva,gpqa` | Comma-separated folders in `eval/data/` |
| `GPUS` | `0` | Comma-separated GPU ids |
| `PRECISION` | `bf16` | `bf16`, `fp16` or `fp32` |
| `OUTPUT_DIR` | `outputs/eval` (per precision) | Finished results in this folder are reused |
| `GPU_MEM` | `0.9` | Fraction of GPU memory vLLM may use |
| `K_VALUES` | `8` | pass@k values to report |

Sampling: 8 samples per problem, temperature 0.7, top-p 0.95, up to 16,384 new tokens.

Available benchmarks in `eval/data/`: `math`, `aime`, `aime25`, `aime26`, `amc`, `minerva`,
`olympiadbench`, `gpqa`, `cn_math_2024`, `gaokao`, `grade_school_math`, `kaoyan`.

### Evaluate every checkpoint of a run

The `eval/eval_opsd_*.sh` scripts convert each `global_step_<N>` of a run (skipping ones already
converted) and evaluate it. Copy one and set `RUN_DIR` to your run, `OUTPUT_DIR` to where results
should go, and the paths `VERL_PYTHON` and `VERL_DIR` to your training environment and
`third_party/verl`:

```bash
GPU=0 STEPS="100 200 300" bash eval/eval_opsd_hient50_rkl_0.6b.sh
```

## Repository layout

| Path | Content |
|---|---|
| `configs/opsd/` | Training configs per model |
| `train_scripts/` | Training launchers |
| `third_party/verl/` | Modified verl |
| `src/` | OPSD prompt formatting, rewards, entry points |
| `data/verl/` | Training and validation parquet files |
| `eval/` | Evaluation script, prompts and benchmark data |
| `analysis/` | Entropy and comparison analysis and plots |
| `gen_data/` | Sampling and filtering scripts for SFT data |
| `outputs/` | Checkpoints and eval results (not in git) |
