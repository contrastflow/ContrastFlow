# π0.5 LIBERO-PRO: provenance of the results

The paired π0.5 evaluation covered 2,000 episodes (4 suites × 10 tasks × 50 trials) per policy.

| | Spatial | Object | Goal | Long | Overall |
|---|---|---|---|---|---|
| Base pi0.5 (omega 0, same harness and episodes) | 51.2 (256) | 19.2 (96) | 33.6 (168) | 6.2 (31) | 27.6 (551) |
| ContrastFlow (omega 2, rho 15 %, both cameras) | **56.0** (280) | **24.0** (120) | **40.6** (203) | **11.8** (59) | **33.1** (662) |

The table gives success rates and the number of successful episodes out of 500 per suite (2,000 overall).

The paper's Table 1 prints the base policy's row from an earlier evaluation (50.0 / 17.8 / 34.4 / 5.2, overall 26.9). The
base row above pairs episode by episode with the ContrastFlow run. Both used the same harness, task groups, prompts, step
caps and seed.

## Setting of the ContrastFlow run

- Policy: the official `pi05_libero` checkpoint (openpi), converted to PyTorch, bfloat16.
- Guidance: v = v+ + omega (v+ - v-) with omega = 2 on every action dimension; the first of the 10 Euler steps is unguided.
- v-: the input embeddings of the top 15 % of image tokens, ranked by the instruction's attention at layer 12 after the
  attention-sink filter, are set to zero, separately in the agent-view and the wrist camera.
- Execution: 10 Euler steps per call, the first 5 actions of each chunk are executed (replan every 5 steps).

## Evaluation protocol

- LIBERO-PRO swap suites `libero_{spatial,object,goal,10}_swap`, tasks 0-9, trials 0-49; trial t uses init state t of its task.
- 256 x 256 renders of the agent-view and wrist cameras; 10 wait steps with the dummy action before the first policy call;
  at most 350 control steps (Long: 500); success = the environment's done flag.
- The original task instruction as the prompt.
- Seed 7, one noise stream per evaluation process, 8 environments of one task per process.
- Note: the LIBERO-PRO repository suggests other step caps (220 / 280 / 300 / 520). We used 350 / 500 for every method we compared,
  following earlier pi0.5 LIBERO evaluations.

## Hardware and reproducibility

- Run on NVIDIA H100 NVL GPUs, with two of the 18 task groups (Goal group 2, Spatial tasks 5 and 6) on an A100; GPU
  rendering through EGL; November 2026. The base run used the same evaluator with omega 0.
- About 25 GB of GPU memory per evaluation process (17.5 GB for the policy, the rest for 8 simulators).
- Outcomes are deterministic for a fixed process, seed and machine, but not across machines or renderers: GPU rendering differs at
  pixel level between GPU models, and the policy's noise stream changes with the order in which episodes finish. In our own repeats,
  a different noise stream alone changed the outcome of about 10 % of Spatial episodes and 1 % of Object episodes. Expect a
  replication to land within a few points of each suite's number, with the overall gain over the base policy preserved.
- Six task groups failed at start-up before saving any episode and were started again from scratch (same noise stream as a first
  run). One group (Spatial tasks 0, 2, 3) stopped after 40 saved episodes and was resumed: the runner keeps every saved episode
  and runs only the missing trials, so no episode was repeated or dropped. Its resumed episodes have the same scenes and prompts
  but a different noise stream than an uninterrupted run.
