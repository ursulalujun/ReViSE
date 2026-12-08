# ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement

<p align="center">
  <a href="https://arxiv.org/abs/2612.01887"><img alt="arXiv: 2611.31002" src="https://img.shields.io/badge/arXiv-2612.01887-b31b1b?style=flat-square"></a>
  <a href="https://ursulalujun.github.io/ReViSE-Homepage/"><img alt="Project Page: Website" src="https://img.shields.io/badge/Project%20Page-Website-29618a?style=flat-square"></a>
  <img alt="Hugging Face model release pending" src="https://img.shields.io/badge/Hugging%20Face-Model%20pending-ffd21e?style=flat-square&amp;logo=huggingface">
  <img alt="Hugging Face dataset release pending" src="https://img.shields.io/badge/Hugging%20Face-Dataset%20pending-ffd21e?style=flat-square&amp;logo=huggingface">
</p>

<p align="center">
  <img src="docs/teaser.png" alt="ReViSE teaser: corrective visual supervision versus explicit trajectory correction" width="900">
</p>

ReViSE (Reflective Visual Supervision for Embodied Policies) replaces the explicit expert intervention with corrective vision-language supervision generated automatically from the policy's own failed rollouts. By balancing policy performance with the cost of correction, ReViSE paves the way for efficient policy self-improvement at scale.

**Release checklist**

- [x] Release the paper on arXiv.
- [x] Open-source the data annotation and training code.
- [ ] Upload the first-turn training dataset to Hugging Face.
- [ ] Upload the Qwen3.5-VLA baseline checkpoint and the first-turn trained checkpoint to Hugging Face.

## Requirements

- **Training.** Linux, Python 3.12, a CUDA-enabled PyTorch 2.6 installation, and eight CUDA GPUs for the reference configuration. Use a CUDA toolkit and C++ compiler compatible with the PyTorch build if installing CUDA extensions from source.
- **Rollout and evaluation (optional for training).** ReViSE bundles the reference LIBERO-PRO simulator, scene assets, corrected BDDL files, and 6,000 official initial states across the base, swap, and task conditions in each of the four suites. Install the simulator dependencies with `python -m pip install -e '.[sim]'`. Use the system OSMesa library (for example, `libosmesa6` on Ubuntu) for CPU rendering, or use `--render-backend egl` with working NVIDIA EGL drivers. Annotation also requires an OpenAI-compatible vision endpoint for the assessor, annotator, and filter. [LIBERO-PRO attribution and licenses](src/revise/_vendor/libero-pro/NOTICE.md)
- **Storage.** Allow space for the first-turn dataset (~23 GiB), both model downloads, and training checkpoints. Downloaded assets and run outputs are ignored by Git.

From the repository root, set up the environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.6.0 torchvision==0.21.0
python -m pip install --no-build-isolation -e '.[train,test]'
python -m pip install --no-build-isolation flash-attn==2.7.4.post1
```

Choose the CUDA-enabled PyTorch wheel index for your system if the default index does not supply it. Verify that `torch.cuda.is_available()` is true before training. If `flash-attn` cannot be built locally, use a wheel matching the installed Python, CUDA, and PyTorch versions.

## Rollout and Annotation

### 1. Download the model and training data when available

Once the ReViSE assets are published, set `REVISE_MODEL_REPO` and `REVISE_DATA_REPO` to their Hugging Face repository IDs before running the download commands below. Use `hf auth login` first if access is gated, and record the model and dataset revisions for repeatable runs.

```bash
export REVISE_MODEL_REPO='YOUR_HF_ORG/qwen35_vla'
export REVISE_DATA_REPO='YOUR_HF_ORG/ReViSE-first-turn'

hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir assets/qwen35_backbone
hf download "$REVISE_MODEL_REPO" model.safetensors norm_stats.json \
  --local-dir assets/qwen35_vla
hf download "$REVISE_DATA_REPO" --repo-type dataset --local-dir data/first_turn
```

| Local directory | Contents |
| --- | --- |
| `assets/qwen35_backbone/` | The pinned Qwen backbone, configuration, processor, and tokenizer. |
| `assets/qwen35_vla/` | The exact stage-2 VLA initialization (`model.safetensors`) and its matching `norm_stats.json`. The backbone alone is not a VLA checkpoint. |
| `data/first_turn/` | `manifest.json`, `SHA256SUMS`, and the referenced action and VQA files, at the root of the Hub dataset snapshot. |

Check the files before training:

```bash
(cd assets/qwen35_backbone && sha256sum -c ../../configs/reference_backbone.sha256)
(cd assets/qwen35_vla && sha256sum -c ../../configs/reference_assets.sha256)
(cd data/first_turn && sha256sum -c SHA256SUMS)
```

The frozen split contains 573 successful trajectories, 672 verified hindsight relabels, and 46,529 corrective VQA examples. It contains no other turns. The new filter below is not applied retroactively to this split. See [data format](data/README.md) for details. To train on the frozen split, skip directly to [Training](#training).

### 2. Collect and annotate new rollouts (optional)

The script uses the bundled LIBERO-PRO simulator and the active Python environment by default. If you installed the simulator dependencies in a separate environment, pass its interpreter with `--simulator-python`. For OSMesa, `--simulator-library-path` and `--simulator-preload` configure the simulator subprocesses. Set `OPENAI_API_KEY`, `ASSESSOR_MODEL`, `ANNOTATOR_MODEL`, and `FILTER_MODEL` in your shell before running. Set `OPENAI_BASE_URL` if using a non-default endpoint:

```bash
scripts/run_libero_collect_assess_annotate.sh \
  --base-model assets/qwen35_vla/model.safetensors \
  --backbone assets/qwen35_backbone \
  --norm-stats assets/qwen35_vla/norm_stats.json \
  --output runs/collection_turn_1 \
  --max-successful-episodes-per-task 20 \
  --retry-group-success-threshold 10 --retry-failed-attempts 3 \
  --annotation-mode both \
  --assessor-model "$ASSESSOR_MODEL" \
  --annotator-model "$ANNOTATOR_MODEL" \
  --filter-model "$FILTER_MODEL"
```

- **Collect.** Initial collection stops a task group at the success cap (`0` disables the cap). Groups with strictly fewer successes than the retry threshold receive up to the specified attempts per failed scene (`0` threshold selects all groups; `0` attempts disables retries).
- **Assess and annotate.** After retries, annotate failures only. `grounding` uses simulator bboxes and VLM points and approach lines; `dense-caption` uses natural language; `both` enables both. The [runtime prompts](src/revise/annotation/prompts) define each request. Use `--skip-relabel` to skip separately verified hindsight relabels.
- **Filter and export.** The filter sees the original frame, question and instruction, plus an overlay for spatial answers. Only accepted answers enter `training_data/manifest.json`; decisions are recorded in `training_data/audit.jsonl`. New runs do not edit `data/first_turn`. Reuse the script with a new checkpoint and output directory for another turn.

To measure policy success without annotating rollouts, see [Evaluation](#evaluation).

## Training

Choose the training data source before running the joint training configuration:

- **Reproduce the first-turn result.** Once the dataset and matching base model are available, use `data/first_turn/manifest.json`. This uses the same frozen training data as the reference run; no simulator rollouts or VLM annotations are needed.
- **Train on your own rollouts.** Run [Collect and annotate new rollouts](#2-collect-and-annotate-new-rollouts-optional), then replace `--manifest` below with `runs/collection_turn_1/training_data/manifest.json` (or the manifest under your chosen collection output). Use a different training output directory. This uses the same training configuration with newly generated data, not an exact reproduction of the released result.

From the same environment, run:

```bash
torchrun --standalone --nproc-per-node=8 -m revise.training.train \
  --config configs/qwen35_vla_libero_cotrain.yaml \
  --manifest data/first_turn/manifest.json \
  --backbone assets/qwen35_backbone \
  --initial-checkpoint assets/qwen35_vla/model.safetensors \
  --norm-stats assets/qwen35_vla/norm_stats.json \
  --output runs/first_turn
```

The config uses DeepSpeed ZeRO-2 with BF16, 35,000 optimizer steps, batch size 4 per GPU, and gradient accumulation 2. The learning-rate schedule warms up for 5,000 steps and decays by cosine through step 30,000 to a 0.1 floor. Each microbatch is all action or all VQA (6:1 sampling ratio; loss weights 1.0 and 0.1). Action windows preserve each trajectory's native sampling rate (10 or 20 Hz), and corrective VQA coordinates use the same 448×448 letterbox as the image.

## Evaluation

The public LIBERO-PRO benchmark covers **base**, **swap**, and **task** across four suites. Each condition has 40 tasks and 2,000 official initial states, for **120 tasks and 6,000 episodes** in a full evaluation. Each task uses its 50 official states in file order (indices 0–49).

The evaluation uses the LIBERO-PRO simulator and benchmark files bundled with ReViSE. [Initial states](src/revise/_vendor/libero-pro/libero/libero/init_files) · [BDDL scene definitions](src/revise/_vendor/libero-pro/libero/libero/bddl_files)

Activate the ReViSE environment with the simulator dependencies installed and run the command from the repository root. Use the same backbone and normalization stats as in training. To evaluate the starting policy, set `--base-model` to `assets/qwen35_vla/model.safetensors`. The `--seeded-evaluation` flag makes policy sampling repeatable per episode.

```bash
scripts/run_libero_collect_assess_annotate.sh \
  --evaluate-only --seeded-evaluation \
  --base-model runs/first_turn/ckpt/35000/model.safetensors \
  --backbone assets/qwen35_backbone \
  --norm-stats assets/qwen35_vla/norm_stats.json \
  --render-backend osmesa --policy-gpus 0 --policy-batch-size 1 \
  --suites libero_spatial,libero_object,libero_goal,libero_10 \
  --conditions base,swap,task --task-indices all \
  --episodes-per-task 50 --seed 20261005 \
  --output runs/eval_first_turn
```

In `runs/eval_first_turn/collection/resilient_rollout_summary.json`, confirm `initial_state_source: libero_pro_benchmark`, `complete: true`, and `completed_episodes: 6000`. Compute overall success rate as `successful_episodes / completed_episodes`. Use a fresh output directory for each checkpoint and keep the ReViSE revision, task selection, episode count, renderer, and policy seed fixed for comparisons.

## Iterative Self-Improvement

To run multiple rounds, use the same simulator setup and VLM credentials as in [Rollout and Annotation](#rollout-and-annotation). The script evaluates the starting checkpoint, then repeats **rollout → assessment, annotation, and filtering → co-training → evaluation**. Each round initializes from the previous round's final checkpoint, starts a new optimizer, and trains on that round's newly exported data.

```bash
python scripts/run_libero_iterative_self_improvement.py \
  --base-model assets/qwen35_vla/model.safetensors \
  --backbone assets/qwen35_backbone \
  --norm-stats assets/qwen35_vla/norm_stats.json \
  --config configs/qwen35_vla_libero_cotrain.yaml \
  --assessor-model "$ASSESSOR_MODEL" \
  --annotator-model "$ANNOTATOR_MODEL" \
  --filter-model "$FILTER_MODEL" \
  --train-gpus 8 --policy-gpus 0 \
  --eval-episodes-per-task 50 \
  --min-improvement-pp 1.0 --patience 2 --max-rounds 5 \
  --output runs/iterative_self_improvement
```

- **Fixed validation.** The loop uses a separate sampled validation split with fixed initial states and policy seeds to decide when to stop. That split is excluded from training and does not overlap the official benchmark. Use [Evaluation](#evaluation) for final reporting.
- **Stopping rule.** Stop after two consecutive rounds whose success rate improves by less than 1.0 percentage point over the previous best, or after five rounds, whichever comes first. A tie or regression counts toward patience. Incomplete evaluations fail the run rather than count as a plateau.
- **Outputs.** Use a new output directory for each run. `progress.json` records all evaluation rates, the stopping reason, and the best checkpoint (which may be the starting checkpoint). Per-round rollouts, manifests, checkpoints, and evaluation summaries are kept in separate directories. `--max-steps` overrides the training budget per round for debugging.

## Citation

~~~bibtex
@misc{lu2026revise,
  title = {{ReViSE}: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement},
  author = {Lu, Xiaoya and Wu, Zhichao and Wang, Sukai and Chen, Zeren and Xie, Wenyuan and Han, Feng and Ju, Runkun and Cai, Xiaowei and Liu, Chiming and Sheng, Lu and Shan, Wei and Yao, Maoqing and Shao, Jing and Ren, Guanghui},
  year = {2026}
}
~~~
