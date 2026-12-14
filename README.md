# RSI: On-Policy Self-Distillation (OPSD) on math12k

This repo trains Qwen3 models with on-policy self-distillation (OPSD) using a modified copy of
[verl](third_party/verl) and evaluates them on math benchmarks with vLLM.

In OPSD the model teaches itself:

- **Student:** the model being trained. It answers each problem (4 samples per problem), and
  training happens on these responses.
- **Teacher:** a frozen copy of the starting model (`teacher_mode: fixed`). It reads the same
  problem with the final answer added to its prompt, then scores the student's response token by
  token.
- **Loss:** at each response token, the divergence between the teacher's and the student's
  next-token distributions. Forward KL, KL(teacher ‖ student), by default (`beta: 0.0`); reverse
  KL, KL(student ‖ teacher), with `divergence=reverse`. The distributions cover the teacher's top
  100 tokens plus one bucket for the remaining probability (`top_k_distill: 100`,
  `distill_add_tail: true`), and each term of the sum (one token, one vocabulary
  entry) is clipped at 0.05 (`jsd_token_clip`).

## 1. Training environment

Requirements: Linux, NVIDIA GPUs (used on H100, driver 580), CUDA 12.x toolkit, Python 3.12.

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

Then point the training scripts at your environment. Every `train_scripts/opsd/qwen3_*/*.sh` contains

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
| Qwen3-1.7B | 2 | `configs/opsd/qwen3_1_7b_opsd.yaml` |
| Qwen3-4B | 2 | `configs/opsd/qwen3_4b_opsd.yaml` |
| Qwen3-8B | 2 | `configs/opsd/qwen3_8b_opsd.yaml` |

```bash
# Baseline OPSD (forward KL on all tokens)
GPUS=0,1 bash train_scripts/opsd/qwen3_4b/fkl_all.sh

# Override any config value on the command line
GPUS=0,1 bash train_scripts/opsd/qwen3_4b/fkl_all.sh num_epochs=1 save_steps=50
```

Every model trains on two GPUs, chosen with `GPUS` (default `2,3`). The batch size does not depend
on the number of GPUs, so all model sizes take the same number of steps.

### Experiment grid

Scripts live in `train_scripts/opsd/qwen3_<m>/` (`<m>` = `1_7b`, `4b`, `8b`), one per setting:
3 token sets × 2 divergences = 6 settings per model. All use the same learning rate (1e-6),
4 epochs, a checkpoint every 100 steps and 2 GPUs.

| Tokens trained on | Forward KL, KL(teacher ‖ student) | Reverse KL, KL(student ‖ teacher) |
|---|---|---|
| All tokens | `fkl_all.sh` | `rkl_all.sh` |
| 50% highest entropy | `fkl_hient.sh` | `rkl_hient.sh` |
| 50% lowest entropy | `fkl_loent.sh` | `rkl_loent.sh` |

```bash
GPUS=0,1 bash train_scripts/opsd/qwen3_8b/rkl_loent.sh
```

The settings map to these options, which you can also pass to any script:

| Option | Effect |
|---|---|
| `divergence=reverse` | Reverse KL instead of forward KL |
| `entropy_select=high\|low`, `entropy_select_ratio=0.5` | Train only on the highest- or lowest-entropy tokens of each response, ranked by the student's entropy (`entropy_select_source=teacher` ranks by the teacher's) |

`divergence=reverse` needs `beta: 0.0` or `1.0` in the config.

### Outputs

Runs are written to `outputs/math12k/<Model>/<experiment>/<timestamp>/`. The experiment name gets a
suffix from the options, for example `opsd_hient50`, `opsd_loent50_rkl`.
Checkpoints are saved every `save_steps` steps as `global_step_<N>/actor/` in FSDP format.

## 4. Evaluation

### Evaluation environment

[`eval/eval.sh`](eval/eval.sh) runs vLLM in its own Python environment, given by `EVAL_PYTHON`
(default `/home/cuong/miniconda3/envs/llama311/bin/python`). That environment has vLLM 0.23.0,
torch 2.11 and transformers 5.6. Any environment with `vllm`, `transformers`, `latex2sympy2` and
`word2number` should work; set it with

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
| `MODEL_PATH` | `Qwen/Qwen3-0.6B` (pass your model) | Hugging Face id or a converted checkpoint directory |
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

Convert and evaluate each saved step in a loop (run from the repo root, training environment active
for the conversion; conversion is skipped when a step already has Hugging Face weights):

```bash
RUN_DIR=outputs/math12k/Qwen3-4B/opsd_hient50_rkl/<timestamp>
for step in 100 200 300; do
    actor=$PWD/$RUN_DIR/global_step_$step/actor
    ls $actor/huggingface/*.safetensors >/dev/null 2>&1 || \
        (cd third_party/verl && python -m verl.model_merger merge --backend fsdp \
            --local_dir $actor --target_dir $actor/huggingface)
    bash eval/eval.sh $actor/huggingface math,aime,amc 0 bf16 outputs/eval/opsd_hient50_rkl_4b
done
```

## Repository layout

| Path | Content |
|---|---|
| `configs/opsd/` | Training configs per model |
| `train_scripts/opsd/` | Training launcher (`_run_verl.sh`) and one folder of scripts per model |
| `third_party/verl/` | Modified verl |
| `src/` | OPSD prompt formatting, rewards, entry points |
| `data/verl/` | Training and validation parquet files |
| `eval/` | Evaluation script, answer grading (`eval/utils/`), prompts and benchmark data |
| `outputs/` | Checkpoints and eval results (not in git) |
