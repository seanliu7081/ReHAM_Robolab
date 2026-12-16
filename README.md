# ReHAM_Robolab

**ReHAM** execution harness with the certifying **TRACE** trajectory planner on **NVlabs/RoboLab (RoboLab-120)** DROID manipulation tasks (Franka Panda 7-DoF + Robotiq 2F-85, 3 calibrated RGB-D views), operating under strict real-robot-equivalent observation legality (`private_key_matches == 0`).

- **`src/reham_robolab/`** — The **ReHAM** execution harness: policy-legal DROID interface, 3-view RGB-D perception & voxel occupancy mapping, multi-view calibrated ranging + SAM 3.1 measurement tool, compliant contact execution, and modular execution/feedback upgrades.
- **`src/traceplan/`** — **TRACE**, our certifying free-space trajectory planner (collision-checked whole-arm and attached-payload trajectory synthesis and joint-speed retiming).

---

## Setup From Scratch

Everything needed to run from a fresh clone is automated by [`scripts/setup_env.sh`](scripts/setup_env.sh) and verified by [`scripts/check_setup.py`](scripts/check_setup.py).

### Option 1: Full GPU + RoboLab + Isaac Sim + SAM 3.1 (Live Benchmark Evaluation)

**Host prerequisites (Linux + NVIDIA GPU):**
- `git`, `git-lfs` (`sudo apt install git-lfs` — required because RoboLab stores `.usd` / `.hdf5` / `.npz` assets in Git LFS)
- `ffmpeg` (`sudo apt install ffmpeg` — required by RoboLab for episode videos)
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Hugging Face access to the gated [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) checkpoint (`sam3.1_multiplex.pt`, ~3.3 GB)

**One-command setup:**

```bash
git clone https://github.com/seanliu7081/ReHAM_Robolab.git
cd ReHAM_Robolab

# Optional: export HF_TOKEN="hf_..." if downloading SAM 3.1 weights automatically
./scripts/setup_env.sh
```

What `./scripts/setup_env.sh` does automatically:
1. Clones `NVlabs/RoboLab` at pinned commit `dc3383888b7279b4256312268a35a5f9046c44d3` into `third_party/RoboLab` and pulls its Git LFS assets.
2. Creates RoboLab's Python 3.12 environment (`uv sync --python 3.12 --extra isaac60`, Isaac Sim 6.0.1 + Isaac Lab 3.0 beta) and links `.venv -> third_party/RoboLab/.venv`. Pass `--stack isaac51` or `--stack isaac50` if you prefer Isaac Sim 5.x (Python 3.11).
3. Clones `facebookresearch/sam3` at pinned commit `f1647e8d0c1d280991f4d1b7d974c2704537fe66` into `third_party/sam3`, installs SAM 3.1's runtime dependencies (`timm`, `ftfy`, `regex`, `iopath`, `einops`, `pycocotools`, `psutil`, `huggingface-hub`) and `reham-robolab` (`trimesh`, `rtree`, `PyJWT[crypto]`, `pytest`) while preserving RoboLab's pinned `torch`, `numpy`, and `setuptools<81`.
4. Downloads `sam3.1_multiplex.pt` from `facebook/sam3.1` to `artifacts/models/sam3.1_multiplex.pt` (skip with `--skip-sam3-weights`, or download later with `./scripts/setup_env.sh --weights-only`, or override path via `REHAM_SAM3_CHECKPOINT`).
5. Runs `scripts/check_setup.py` to report the status of every component.

### Option 2: Lightweight CPU-Only Setup (Offline Unit Tests Only)

No GPU, Isaac Sim, RoboLab, or SAM 3.1 weights required:

```bash
git clone https://github.com/seanliu7081/ReHAM_Robolab.git
cd ReHAM_Robolab
./scripts/setup_env.sh --cpu-only
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
```

### Authentication (OpenAI Responses API)

`AstraClient` (`src/reham_robolab/llm.py`) calls `https://api.openai.com/v1/responses` and supports two authentication methods:

- **Standard API key (recommended):**
  ```bash
  export OPENAI_API_KEY="sk-..."
  ```
- **Sign in with ChatGPT (OAuth subscription route):**
  ```bash
  .venv/bin/python scripts/chatgpt_login.py login
  .venv/bin/python scripts/chatgpt_login.py status
  ```
  Tokens are stored outside the repository at `~/.config/reham_robolab/chatgpt_plan` (override with `REHAM_AUTH_STORE`).

**Model selection (`--model`):** The default `--model` is `gpt-6.2-astra` (used for the benchmark table below). Pass `--model <model_id>` pointing to any publicly available OpenAI Responses API model with vision and strict JSON-schema support if `gpt-6.2-astra` is not enabled on your account.

### Verify Everything Before Running

```bash
.venv/bin/python scripts/check_setup.py
```

---

## Harness Modes

Select a preset with `--mode`, or compose a custom ablation subset with `--features`. Selected settings are locked in `launch.json` so resumed runs remain consistent.

| Mode (`--mode`) | Enabled Features | Prompt / Schema vs `baseline` | Description |
| :--- | :--- | :--- | :--- |
| **`baseline`** | *(none)* | Baseline | Base ReHAM + TRACE harness. |
| **`execution`** | `close_gate`, `self_clearance`, `contact_leash`, `standoff_relay`, `thin_attach`, `limit_escape` | **Byte-identical** | Execution and perception upgrades only — zero changes to model instructions or request schema. |
| **`full`** | All 6 execution features + `protocol_feedback` + `finish_review` + `trace_search` | Appends structured feedback field docs (`+1.7%` net input tokens) and the finish-review addendum | Execution upgrades plus native `1280×720` depth ranging, anchor memory, structured execution/settle feedback, 6-decimal numeric compaction, TRACE's search by pose (`trace_search`, in `full` since 2026-12-11; earlier `full` runs had it off), and the finish review (`finish_review`, in `full` since 2026-12-11 after its Stage-2 check; earlier `full` runs, params hash `befbab08`, had it off). |

### Feature Switches (`--features`)

| Feature Name | Module(s) | Description |
| :--- | :--- | :--- |
| `close_gate` | `close_gate.py` | Detects support-pinned gripper closes and performs kinematics-guided back-off with lift probing before confirming `stable_gap`. |
| `self_clearance` | `self_clearance.py`, `perception.py`, `retime.py` | Prevents robot self-occlusion pixels from blocking free-space priors, exempts the base-mount pedestal from full-height blocking, and enforces joint-velocity limits during retiming. |
| `contact_leash` | `contact_leash.py` | Stiffness-bounded empty-hand contact approach using rotation-free Jacobian stiffness and kinematic progress touch detection. |
| `standoff_relay` | `standoff_relay.py` | Allows a follow-up contact `move_to_pose` to bridge a certified TRACE standoff along `-approach` within transit arrival tolerance. |
| `thin_attach` | `thin_attach.py` | Proprioceptive thin-object grasp certification (finger off closed stop + continuous rise) and slip-to-thin grip handover without false `grip_lost`. |
| `limit_escape` | `limit_escape.py` | Noise-floored unidirectional joint-limit release, active inward brake recovery, and upright-first wrist planning before flipped-wrist fallback. |
| `protocol_feedback` | `protocol.py`, `measure.py`, `droid_sim.py` | Native `1280×720` point ranging with `local_geometry`, `measured_anchors` (latest 8), `segment_history` targets/stop details, structured feedback (`close_check`, `thin_check`, `joint_limit` direction, `finish_settle_review` clearances), and 6-decimal request compaction. |
| `trace_search` | `traceplan/service.py`, `traceplan/search.py`, `traceplan/solvers.py`, `tracemotion.py` | TRACE requests search by distinct end pose: straight lines to 4 poses with posture retry, certified planner seeds returned first, then one search per pose (2 seeds) on one 10 s clock for the whole call, and the most useful failure reported. The harness reuses IK answers between the straight and full requests and skips straight lines that already failed. |
| `finish_review` | `reham.py`, `protocol.py` | On a tentative finish: rises an open, empty hand clear of the scene before the settle hold (orientation kept; skipped when observed surface lies between the open pads), reads the fingers on every settle-hold step so a slipped thin hold is released before the review, adds the whole held object's lowest point (payload model + RGB-D cluster at the pads) for a closed hand that holds something, and sends a structured inventory / seating / clearance checklist with every settle review. |
| `self_collision_escape` | `droid_model.py`, `self_escape.py`, `reham.py`, `body.py`, `tracemotion.py` | Outside every preset until its live check passes. Replaces the contact-segment self-collision stop (DROID self model, 4 mm band) with a self-distance zone guard on encoder data and the robot model: a step that would enter the 5.5 mm zone is scaled or stopped beforehand, inside the zone a step is allowed when its predicted and measured self clearance stay at least the segment-entry clearance minus 0.3 mm and above 1 mm, or no lower than plain coasting gives, else it is scaled or stopped (a hold step below plain coasting stops), with a finger-sweep check for `set_gripper` and a gravity-sag correction of the wrist prediction; the null-space posture relief is built but off by default (`relief_rad` 0.0); a 0-action self refusal no longer ends the candidate loop. TRACE adds a self term to its arm check (a path that starts near the band may leave it, but not below 1 mm, or 0.3 mm below its start if that is lower, and not more than 0.5 mm deeper on the fine metric than its best so far) and prefers self-clear IK end postures. Refusals report the closest pair, the clearances and a hand escape direction. |
| `limit_pin_escape` | `limit_pin.py`, `guard.py`, `reham.py`, `tracemotion.py` | Outside every preset until its live check passes. A transit that starts with a wrist or arm joint pinned at (or within 10 mrad of) a limit gets up to 4 checks in its start zone in which that joint may read at its stop (not below its start margin minus 0.6 mrad, and not while the self distance falls into a 14 mm band); the contact predictor holds such joints. In a contact move, a wrist joint (J5-J7) that the load holds at its limit (the command asks >= 2 mrad inward, the joint does not move) gets an inward command offset of 30, then 60, then 90 mrad, one step each, each step previewed first (joint preview, the scene against the coast without the offset, one step and a 15-step settle, a 14 mm self-distance band, unknown space, the held payload against the arm links); once freed the offset decays; a wait or gripper move at the limit is not stopped while the joint stays put (30 steps). Results report pin, pinned_joint, pinned_limit, pinned_margin_rad, pin_escape and pin_max_bias_rad. No prompt change (`prompt_addendum` False). |
| `observe_wrist_load` | `wrist_load.py`, `wrist_control.py` | Log causal J5–J7 disturbance estimates during held contact motions. This diagnostic mode is exclusive with the two active modes. |
| `persistent_wrist_load` | `wrist_load.py`, `wrist_control.py`, `reham.py` | Check a first-step recovery only when the current command would stop on one wrist joint and the same grasp has recent evidence of inward motion under load. |
| `adaptive_wrist_load` | `wrist_load.py`, `wrist_control.py`, `limit_pin.py` | Check the adjacent F9 level after a measurable but insufficient response. Refuse a new intervention on uncertain response, unknown payload clearance or conflicting intent. |

### Experimental wrist recovery in RoboLab simulation

Each mode requires `self_collision_escape` and `limit_pin_escape`. All presets leave them off. For a matched control, use the features in `full` plus `self_collision_escape,zone_guard_align,limit_pin_escape`. Add either active feature or both for ablations. Internal keys WO, WP and WR correspond to the rows above. The prompt and null-space relief setting are unchanged.

Only a completed physical step can add evidence. The observer uses encoder states and applied actuator targets to estimate an equivalent angular disturbance. It cannot identify object mass or exclude every hidden support. All added commands must pass normal F9 and F7 checks. The upper bias levels are specific to the RoboLab simulator. This experimental controller has no hardware validation.

The `v9_wrist_*` events preserve segment order, proposals, actual send attempts, measurements and exits. A send alone does not demonstrate recovery. For local CPU verification run `.venv/bin/python -m pytest -q tests/test_wrist_load*.py`.


---

## Quick Start

### 1. Run Offline Unit Tests (CPU only)

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
```

> **Note on skipped tests:** In a fresh checkout, ~23 archive-replay regression tests skip in a full RoboLab environment (and 31 skip in `--cpu-only` mode, where 8 additional RoboLab / Isaac Lab integration tests also skip) because they require unpublished local archived run recordings (`runs/robolab120_baseline_seed0`), optional offline analysis fixtures (`REHAM_RETIME_MODEL`, `REHAM_CONTACT_LEASH_ROWS`), or a RoboLab / Isaac Lab install. All self-contained unit and closed-loop CPU plant tests (`548+` on CPU-only, `563+` with RoboLab) run and pass out of the box.

### 2. Run a 1-Task Smoke Evaluation

```bash
.venv/bin/python scripts/launch_robolab_eval.py \
  --mode full --gpus 0 --num-runs 1 --seed 0 --instruction-type default \
  --task BananaInBowlTask \
  --output-folder-name "$PWD/runs/smoke_banana"
```

### 3. Run Multi-GPU RoboLab-120 Evaluations

Repeat the same command to resume; interrupted episodes are isolated under `partial/` and rerun cleanly. Add `--model <model_id>` if overriding the default model.

```bash
# Full ReHAM harness (execution upgrades + structured feedback)
.venv/bin/python scripts/launch_robolab_eval.py \
  --mode full --gpus 0,1,2,3 --num-runs 1 --seed 0 --instruction-type default \
  --output-folder-name "$PWD/runs/robolab120_full_seed0"

# Execution-only ReHAM harness (byte-identical prompt & schema to baseline)
.venv/bin/python scripts/launch_robolab_eval.py \
  --mode execution --gpus 0,1,2,3 --num-runs 1 --seed 0 --instruction-type default \
  --output-folder-name "$PWD/runs/robolab120_execution_seed0"

# Baseline ReHAM harness
.venv/bin/python scripts/launch_robolab_eval.py \
  --mode baseline --gpus 0,1,2,3 --num-runs 1 --seed 0 --instruction-type default \
  --output-folder-name "$PWD/runs/robolab120_baseline_seed0"

# Custom feature ablation on a subset of tasks
.venv/bin/python scripts/launch_robolab_eval.py \
  --features close_gate,self_clearance,contact_leash --gpus 0,1 --num-runs 1 --seed 0 \
  --task BananaInBowlTask JugsOnShelfTask \
  --output-folder-name "$PWD/runs/ablation_seed0"
```

### 4. Audit & Evaluate Results

```bash
# Episode, video, and observation-legality audit (verifies private_key_matches == 0)
.venv/bin/python scripts/audit_robolab_eval.py runs/<run_dir>

# Compare a run against a baseline run (`vs-v8` is kept as a backward-compatible alias)
.venv/bin/python scripts/reham_metrics.py vs-baseline \
  --treatment runs/<run_dir> --control runs/robolab120_baseline_seed0 --out <out_dir>

# Official RoboLab score reader
PYTHONPATH=third_party/RoboLab .venv/bin/python \
  third_party/RoboLab/analysis/read_results.py runs/<run_dir>/merged
```

---

## Repository Structure

```text
ReHAM_Robolab/
├── LICENSE                          # MIT License (source code)
├── assets/
│   ├── LICENSE                      # CC BY-NC-SA 4.0 attribution & license for robot geometry asset
│   └── droid_robot_geometry.npz     # Precomputed 20-body DROID kinematic, gripper & collision geometry
├── scripts/
│   ├── setup_env.sh                 # From-scratch bootstrap (RoboLab + Isaac Sim + SAM 3.1, or --cpu-only)
│   ├── check_setup.py               # Preflight environment & dependency checker
│   ├── chatgpt_login.py             # Optional loopback-only Sign in with ChatGPT OAuth helper
│   ├── eval_robolab.py              # Single-process official RoboLab runner (policy="reham")
│   ├── launch_robolab_eval.py       # Multi-GPU task dispatcher with resume & official merge
│   ├── audit_robolab_eval.py        # Episode, video & observation-legality auditor
│   ├── reham_metrics.py             # Evaluation metrics & offline carried-target collision filter
│   ├── contact_speed_eval.py        # Paired empty-hand contact-speed evaluator
│   ├── eval_gates.py                # Summary gate evaluator
│   ├── task_targets.py / .json      # RoboLab-120 task-target extraction table
│   ├── isaac_contact_tests.py       # Isaac Sim contact testbench
│   ├── self_clearance_replay.py     # Offline TRACE snapshot retiming replay
│   └── build_droid_geometry.py      # Rebuilds assets/droid_robot_geometry.npz from live Isaac Sim
├── src/
│   ├── reham_robolab/               # ReHAM execution harness package
│   │   ├── reham.py                 # ReHAMHarness, ReHAMMotion, run_reham
│   │   ├── protocol.py              # ReHAMProtocol (3-view contract & feedback docs)
│   │   ├── measure.py               # Multi-view calibrated RGB-D + SAM 3.1 ranging
│   │   ├── config.py                # Modes (baseline / execution / full), feature switches & params
│   │   ├── llm.py                   # OpenAI Responses API client (OPENAI_API_KEY or ChatGPT OAuth)
│   │   ├── close_gate.py            # close_gate feature
│   │   ├── self_clearance.py        # self_clearance feature
│   │   ├── contact_leash.py         # contact_leash feature
│   │   ├── standoff_relay.py        # standoff_relay feature
│   │   ├── thin_attach.py           # thin_attach feature
│   │   ├── limit_escape.py          # limit_escape feature
│   │   ├── droid_model.py           # 20-body DROID FK, Jacobian, DLS IK & self-collision
│   │   ├── droid_sim.py             # Policy-legal RoboLab simulator interface
│   │   ├── perception.py            # Ray-carved RGB-D voxel occupancy map & region growing
│   │   ├── tracemotion.py           # TRACE planner integration & execution wrapper
│   │   ├── eval_client.py           # ReHAMInferenceClient for RoboLab's official loop
│   │   └── ...
│   └── traceplan/                   # Certifying TRACE trajectory planner
├── tests/                           # Offline CPU unit & regression tests
├── pyproject.toml
└── .gitignore
```

---

## Benchmark Summary

20-task stratified development suite (seed 0, paired across modes):

| Mode | Successes | TRACE s/m vs `baseline` | Collisions / ep* | Premature Closes (`close_gate` Scope) | J5 Deadlocks | Agent Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** | `7 / 20` (35%) | `1.00×` | `0.25` | `10` | `4` | `433` |
| **`execution`** | `12 / 20` (60%) | `0.43×` | `0.40` | `1` | `1` | `330` |
| **`full`** | `10 / 20` (50%) | `0.43×` | `0.35` | `0` | `0` | `347` |

\* Official RoboLab collisions after grasp-window and offline carried-target filtering (`scripts/reham_metrics.py`). All runs pass `scripts/audit_robolab_eval.py` with `private_key_matches = 0`. Full 120-task evaluations are pending. The `full` row predates `trace_search`.

---

## License

- **Source code (`src/`, `scripts/`, `tests/`):** Released under the **MIT License** — see [`LICENSE`](LICENSE).
- **Precomputed robot geometry (`assets/droid_robot_geometry.npz`):** Derivative work of NVIDIA's Franka Panda + Robotiq 2F-85 USD assets in `NVlabs/RoboLab` (`© 2026 NVIDIA Corporation`), redistributed under **CC BY-NC-SA 4.0** — see [`assets/LICENSE`](assets/LICENSE). It can also be regenerated from RoboLab's robot USD inside Isaac Sim via `scripts/build_droid_geometry.py` (the regenerated file carries the same CC BY-NC-SA 4.0 license).
