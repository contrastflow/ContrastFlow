# ContrastFlow

Code for **Improving Generalist Policies via Contrastive Flow at Test-Time**. This repository implements ContrastFlow
for the π0.5 vision-language-action policy and the Cosmos3 world action model on LIBERO-PRO Swap and RoboLab-120.

ContrastFlow needs no training. For π0.5, each guided step computes two velocities. The first uses the real images (v+).
The second withholds the image tokens that receive the most attention from the instruction (v−). ContrastFlow integrates
the action flow using their difference. On LIBERO-PRO the update is

```
v = v+ + ω (v+ − v−)
```

## Main paper results

Table 1 reports the following overall success rates for the two simulation benchmarks.

| Benchmark | Checkpoint | Base | ContrastFlow |
|---|---|---:|---:|
| RoboLab-120 | π0.5-DROID | 27.1% | **33.7%** (404/1,200) |
| RoboLab-120 | Cosmos3-Nano-Policy-DROID | 36.8% | **40.8%** (490/1,200) |
| LIBERO-PRO Swap | π0.5-LIBERO | 26.9% | **33.1%** (662/2,000) |
| LIBERO-PRO Swap | Cosmos3-Nano-Policy-LIBERO-All-5K | 19.1% | **23.9%** (478/2,000) |

Counts are successful episodes out of the total evaluated. The Cosmos3 base score on RoboLab comes from NVIDIA's default-instruction benchmark. [NVIDIA technical report, Table 19](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf#page=68)

## Cosmos3

The RoboLab sampler uses guidance strength 1 and masks 30% of the tokens in each of the three cameras. The benchmark guide covers both Cosmos3 checkpoints and shows how to run and score each benchmark. [Cosmos3 benchmark guide](benchmarks/cosmos3/README.md)

## RoboLab-120

RoboLab-120 evaluates 120 manipulation tasks with 10 episodes per task and the default instruction. On the full
benchmark, π0.5-DROID succeeds in 325/1,200 episodes (27.1%) and ContrastFlow succeeds in 404/1,200 (33.7%).
The benchmark guide shows how to start the policy server, run the simulator, and score your run. [RoboLab-120 benchmark guide](benchmarks/robolab/README.md)

## LIBERO-PRO

LIBERO-PRO swap suites (objects swap positions), 500 episodes per suite, success rate in %:

| | Spatial | Object | Goal | Long | Overall |
|---|---|---|---|---|---|
| Base policy (π0.5) | 50.0 | 17.8 | 34.4 | 5.2 | 26.9 |
| **ContrastFlow** | **56.0** | **24.0** | **40.6** | **11.8** | **33.1** |
| Δ | +6.0 | +6.2 | +6.2 | +6.6 | +6.2 |

The suite results are from Table 1. [Run and score a π0.5 LIBERO-PRO evaluation](#running-libero-pro)

### π0.5 LIBERO-PRO method

Each policy call (one action chunk) does the following:

1. **Attention.** Encode the prefix (two camera images and the prompt) with PaliGemma. Take the self-attention from the prompt's
   word tokens to each camera's 16 × 16 image tokens at LLM layer 12, averaged over the 8 heads and the prompt tokens.
2. **Sink filter** (`contrastflow/sinks.py`). Zero the fixed attention-sink positions of each camera
   ([`register_masks/`](register_masks)), replace isolated spikes with their neighbours' mean, then apply a light 3 × 3 blur.
3. **Evidence tokens.** Smooth each map with a 5 × 5 box filter and select the top ρ = 15 % of tokens, separately for the
   agent-view and the wrist camera.
4. **Masked prefix.** Encode the prefix again with the input embeddings of those tokens set to zero. The pad mask and positions are
   unchanged.
5. **Guided flow.** Run 10 Euler steps from Gaussian noise. The first step uses v+ only. Every later step uses
   v = v+ + ω (v+ − v−) with ω = 2, on all 32 action dimensions. That includes the gripper and the padded dimensions, which are
   never executed.
6. **Execution.** Execute the first 5 actions of the chunk, then replan.

The π0.5 sampler implements attention selection and the guided Euler steps. [Sampler code](contrastflow/guidance.py)

For more on extracting, cleaning and using attention maps of multimodal models, see our
[AttWarp](https://github.com/dwipddalal/AttWarp) repository (attention-guided image warping for MLLMs, ICLR 2026).

## LIBERO-PRO installation

Tested with Python 3.11, PyTorch 2.7.1 (CUDA 12.6), transformers 4.53.2, MuJoCo 2.3.7 and robosuite 1.4.1 on Linux with NVIDIA
GPUs. The exact package set of the paper run is in [`env/requirements-freeze.txt`](env/requirements-freeze.txt).

**1. openpi** (π0.5 model code, unmodified upstream):

```bash
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi && git checkout fdc03f527881cdfc8ae1a168ed6a20c60edbbbcc
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
# openpi's own PyTorch step: patch transformers with openpi's replacement files
cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

**2. LIBERO-PRO** and the simulator packages, in the same environment:

```bash
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git
cd LIBERO-PRO && git checkout 13613f0cc90e3869b157d34f7a88e7d6041cd423
uv pip install mujoco==2.3.7 robosuite==1.4.1 bddl==1.0.1 robomimic==0.3.0 gym==0.26.2 egl-probe==1.0.2 \
    pyopengl==3.1.9 easydict==1.13 hydra-core==1.3.2 einops==0.8.1 thop==0.1.1.post2209072238 \
    opencv-python==4.11.0.86 future==1.0.0 matplotlib==3.10.3 imageio==2.37.0 wandb==0.19.11
export PYTHONPATH=/path/to/LIBERO-PRO:/path/to/ContrastFlow:$PYTHONPATH
```

These are the versions of the paper run; LIBERO-PRO's own `requirements.txt` pins older ones that do not install next to openpi.
If anything else is missing, install the pinned version from `env/requirements-freeze.txt`. The four swap suites' scene files (BDDL and
init states) ship in [`third_party/liberopro_swap/`](third_party/liberopro_swap). They are byte-identical to the official
LIBERO-Pro release on Hugging Face (`zhouxueyang/LIBERO-Pro`). The scripts point LIBERO at them, so nothing else needs to be
downloaded.

**3. The π0.5 LIBERO checkpoint.** We do not redistribute weights. Download the official `pi05_libero` checkpoint (public bucket,
no account needed) and convert it to PyTorch with openpi's script:

```bash
cd openpi
CK=$(uv run python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))")
uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir $CK --config_name pi05_libero \
    --output_path ${CK}_pytorch --precision bfloat16
cp -r $CK/assets ${CK}_pytorch/      # normalisation statistics; the converter does not copy them from this layout
export CKPT=${CK}_pytorch
```

The conversion is exact: we re-converted the checkpoint and 811 of its 812 tensors are bit-identical to the one used in the
paper. The exception is the action expert's `lm_head`, which the converter initialises randomly and the policy never uses.

## Running LIBERO-PRO

Rendering uses EGL on the GPU (`export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`). One evaluation process runs 8 simulators of one task
in parallel and needs about 25 GB of GPU memory.

```bash
# ContrastFlow (paper defaults: omega 2, rho 0.15, layer 12, both cameras, 10 Euler steps, replan 5, seed 7)
python scripts/eval_liberopro.py --suite libero_spatial_swap --task_ids all --checkpoint $CKPT --out_dir runs/contrastflow

# Score this ContrastFlow run
python scripts/score.py --run runs/contrastflow
```

The suites are `libero_spatial_swap`, `libero_object_swap`, `libero_goal_swap` and `libero_10_swap` (Long). Episodes are capped at
350 control steps, or 500 for Long. Each episode writes one JSON line to `<out_dir>/<suite>/results.jsonl`. A restarted run skips
the trials it already has.

To use the paper's process layout (the task groups in [`scripts/paper_groups.txt`](scripts/paper_groups.txt), one process each):

```bash
CKPT=$CKPT OUT=runs/contrastflow OMEGA=2 bash scripts/run_paper.sh
```

The register masks of the paper run ship in `register_masks/`. To rebuild them for another checkpoint, use
`scripts/build_register_cache.py`, which follows the same procedure.

**Faster, more parallel LIBERO evaluation.** The evaluator here runs 8 environments per process, as in the paper run. For a
larger parallel setup (up to 50 LIBERO or LIBERO-PRO environments in one `SubprocVectorEnv` with batched policy calls), see
our [Anchor-Align](https://github.com/dwipddalal/Anchor-Align) repository:
[`experiments/robot/libero/run_libero_eval_batched.py`](https://github.com/dwipddalal/Anchor-Align/blob/main/experiments/robot/libero/run_libero_eval_batched.py)
and [`experiments/robot/libero_pro/run_libero_pro_eval.py`](https://github.com/dwipddalal/Anchor-Align/blob/main/experiments/robot/libero_pro/run_libero_pro_eval.py).
They are written for Anchor-Align's policy, so they serve as a template for the parallel setup. A different batch size also
changes how the noise stream is split across episodes, so individual outcomes will differ from the paper run.

CPU checks on all four π0.5 LIBERO-PRO suites produced the same selected tokens, velocities and executed actions as the paper runtime. [Parity checks](docs/PARITY.md) · [Evaluation protocol and hardware](docs/PROVENANCE.md)

## Repository layout

```
contrastflow/        guidance.py (attention, evidence tokens, masked prefix, guided flow), sinks.py (sink filter),
                     policy.py (openpi loading, observation and action conversion), libero_env.py (LIBERO-PRO setup)
scripts/             eval_liberopro.py, score.py, run_paper.sh, paper_groups.txt, build_register_cache.py
register_masks/      attention-sink positions per suite and camera (from the paper run)
third_party/         LIBERO-PRO swap scene files (MIT, from the official release)
benchmarks/robolab/  RoboLab-120 task list, DROID policy server, simulator runner, and scorer
benchmarks/cosmos3/  Cosmos3 policy servers, LIBERO-PRO runner and scorer
env/                 exact package versions of the paper run
docs/                PARITY.md, PROVENANCE.md
```

## Citation

```bibtex
@misc{dalal2026contrastflow,
  title  = {Improving Generalist Policies via Contrastive Flow at Test-Time},
  author = {Dalal, Dwip and Jain, Chahit and Potnis, Aditya and Pamichev, Paul and
            Chen, Yanlin and Jain, Unnat and Lazebnik, Svetlana},
  year   = {2026}
}
```

## Related work

The parallel LIBERO evaluation and the attention-map tools mentioned above come from these papers:

```bibtex
@article{dalal2026anchoralign,
  title   = {Generalizable VLA Finetuning via Representation Anchoring and Language-Action Alignment},
  author  = {Dalal, Dwip and Patel, Shivansh and Jain, Chahit and Kim, Jeonghwan and Mishra, Utkarsh and Song, Yuchen and Ha, Hyeonjeong and Baratian, Alex and Ji, Heng and Lazebnik, Svetlana and Jain, Unnat},
  journal = {arXiv preprint arXiv:2607.13429},
  year    = {2026}
}

@inproceedings{dalal2026constructive,
  title     = {Constructive Distortion: Improving {MLLMs} with Attention-Guided Image Warping},
  author    = {Dalal, Dwip and Vashishtha, Gautam and Mishra, Utkarsh and Kim, Jeonghwan and Kanda, Madhav and Ha, Hyeonjeong and Lazebnik, Svetlana and Ji, Heng and Jain, Unnat},
  booktitle = {International Conference on Learning Representations (ICLR)},
  pages     = {23639--23672},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/file/288b63aa98084366c4536ba0574a0f22-Paper-Conference.pdf}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The LIBERO-PRO scene files in `third_party/` keep
their own MIT license, and the π0.5 weights (not included) are subject to their own terms.

## Acknowledgements

This code builds on [openpi](https://github.com/Physical-Intelligence/openpi) (π0.5 model and weights),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). The π0.5
weights are subject to their own license terms.
