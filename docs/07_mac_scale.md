# Q-TRACE at Mac scale

A scaled-down P0 -> P1 -> P2 on one MacBook Pro (M5 Pro, 48 GB), run while the EC2 P0 waits on the
owner. It follows the docs/04 protocol where the Mac allows, and every result from it is labelled
"Mac scale". It does not replace the EC2 study; it de-risks it and may give early signal. Plan
drafted 2 Dec 2026; this file records the plan and the M0 and M1 results (as of 9 Dec).

The scripts are in `mac/` (see "Files" at the end).

## What differs from docs/04

These apply to every stage.

- Runtime: llama.cpp at b1b770d on Metal for every profile, BF16 included (docs/04 uses vLLM for
  P0b's BF16 sampling and llama.cpp for comparisons). One server per profile, `-np` slots.
- Energy: Apple Silicon IOReport counters (GPU, CPU, DRAM) and SMC system load, read without sudo
  (#21), instead of NVML. GPU-only joules are the NVML analogue; system joules are reported next to
  them.
- Containers: amd64 R2E-Gym images under Rosetta in a Docker VM with 8 CPUs and 7 GiB, so fewer and
  smaller containers than docs/04's 4 CPUs and 16 GB each (2 CPUs and 2 GB per attempt). Tool time
  is slower than on EC2.
- Concurrency: M0 and M1 run 6-8 attempts at once on one server, so energy is run-level per block of
  attempts, not attributable per attempt or per turn.
- Scale: tens of tasks per stage instead of hundreds. Every comparison is reported with a paired
  bootstrap CI and called underpowered where it is.
- Runner: the local runner that #20 ports. Its records were converted to the attempt-record format
  agreed in issue #1 (`mac/m0/convert_m0.py`, `mac/m2/convert_m1.py`); the differences are listed in
  the converter's docstring.

## Stages

M0. Proxy pilot (about 1 day). pilot20 x {BF16, Q4_K_M, Q3_K_M} x 4 attempts, with energy.
Measures resolve rate, turns, output and prefill tokens, malformed calls by category, 64K and
turn-limit hits, and minutes and joules per attempt and per resolved task, per profile. It answers
the NariQ question at 4B (is the BF16 vs Q4_K_M gap real?) and sizes M1-M4.

- Decision D0: if BF16 resolves almost nothing on pilot20, the 4B cannot supply training successes
  at this scale; then move M1 to the repos and tasks where it does resolve, or to the 9B.
- Decision D1 (proposed in issue #1 for the owner, applied here for the Mac run only): if the
  Q4_K_M gap is inside bootstrap noise, Q3_K_M becomes the primary profile for M3-M4.

M0b. Energy sub-run (a few hours). energy_subrun15 at 1 slot per profile, so per-turn energy is
attributable. This fits the P0a per-turn energy model with #13's code. Not run yet; it needs mains
power with Low Power Mode off.

M1. Candidate pool, P0b-lite (about 2 days). BF16 sampling on training-repo tasks from pool200, 4
attempts each, to collect successful runs with full token sequences. Tasks with at least 2
successes are where selection can matter.

M2. Scoring, P0c and P0d-lite (hours). Teacher-forced KL of each successful run at the primary
quantized profile through llama.cpp (#11's kl_score helper, #12's pool scorer), and the cost terms
(turns, output tokens). Then the arm picks with #14's selection and a go/no-go check, D2: does the
Q-TRACE score vary within a task, and how often does its pick differ from fewest_turns and random?
If selection has no room, the Mac run stops after M2.

M3. SFT arms, P1-lite. One run per task per arm: random, fewest_turns and qtrace. fewest_joules is
dropped because M1 energy is not attributable per run, and low_entropy is dropped for time. LoRA SFT
with #15's trainer on MPS (it needs the long-context patches in a separate PR), F32 merge with the 48
F32 tensors restored, GGUF convert and quantize with the pinned recipe.

M4. Evaluation, P2-lite. About 30 held-out tasks (a heldout100 subset) x {base, arms} at Q3_K_M,
plus base at BF16 as the reference. Primary: joules per resolved task under the resolve-rate guard.
Analysis with #17's code.

Each stage is resumable and is serial with the others, on one machine.

## Power and sleep

M0 ran mostly on battery with Low Power Mode on and slept with the lid closed (158 sleep gaps
in its energy log). Behaviour (resolve,
turns, tokens, malformed calls) does not depend on the power source, so M0 stays the behavioural
answer; its energy figures are secondary. Every energy measurement from M0b on requires mains power:
the drivers check `pmset -g batt` for `AC Power` before starting, and the pmset log is checked
afterwards for any battery or sleep period in the window. The converters detect system sleep from
gaps in the energy log and leave sleep seconds out of the idle subtraction.

## M0 results (5 Dec)

pilot20 x {BF16, Q4_K_M, Q3_K_M} x 4 attempts = 240 attempts, 8 slots, the docs/04 budgets (64K
context, 100 turns, 180 s tool timeout). Every reader in #6, #7, #12, #13 and #14 loads all 240
converted records with 0 errors and 0 parser mismatches. No infrastructure faults. CIs are 95%
task-clustered paired bootstraps (20 tasks, 10,000 resamples).

| | BF16 | Q4_K_M | Q3_K_M |
|---|---|---|---|
| Resolved | 28/80 (35.0%) | 20/80 (25.0%) | 20/80 (25.0%) |
| Tasks solved at least once (of 20) | 11 | 10 | 10 |
| Malformed calls per attempt | 0.15 | 0.35 | 0.375 |
| 64K context hits | 12.5% | 17.5% | 11.3% |
| Mean turns | 64.3 | 66.5 | 54.9 |
| Mean output tokens | 20.7K | 22.7K | 22.5K |
| Mean wall minutes per attempt (8 slots, Low Power Mode) | 119 | 82 | 65 |

Paired differences:

- Resolve, BF16 - Q4_K_M: +10.0 pts [-1.3, +21.3]. BF16 - Q3_K_M: +10.0 pts [+1.3, +18.8].
  Q3_K_M - Q4_K_M: 0.0 [-12.5, +12.5].
- Malformed per attempt, BF16 - Q4_K_M: -0.20 [-0.41, -0.04]. BF16 - Q3_K_M: -0.23 [-0.33, -0.13].
  The quantized profiles mostly add truncated calls and misnested closing tags.
- Turns, Q3_K_M - Q4_K_M: -11.5 [-22.1, -0.9]. Output tokens do not differ between profiles.

9 of the 20 tasks are solved by no profile and 9 by all three, so the profile gap comes from a few
tasks. 11 tasks have at least 2 BF16 successes out of 4.

### M0 energy (secondary)

The laptop ran on battery or a weak charger with Low Power Mode on for almost the whole run, and the
energy log shows 158 sleep gaps (block sleep time is excluded). Energy is run-level per 40-attempt
block, idle-subtracted (idle package 2.9 W). Read it as a rough relative comparison only.

| Joules per resolved task, idle-subtracted | BF16 | Q4_K_M | Q3_K_M |
|---|---|---|---|
| GPU+DRAM+DCS (NVML analogue) | 14.1 kJ | 16.0 kJ | 14.6 kJ |
| Package | 19.7 kJ | 22.3 kJ | 19.9 kJ |

Per attempt, the quantized profiles use 19-26% less GPU+DRAM+DCS energy than BF16, but they resolve
fewer tasks, so per resolved task the saving disappears. That is the effect Q-TRACE targets.

### M0 decisions (Mac run only)

- D0: the 4B resolves 35% at BF16 and has 11 tasks with at least 2 successes, so M1 goes ahead on
  the 4B with the current repos.
- D1: the Q3_K_M gap to BF16 is outside bootstrap noise, and the Q4_K_M gap sits on its edge. The
  two quantized profiles do not differ in resolve rate or malformed calls, and Q3_K_M runs 21% faster
  per attempt. Q3_K_M is the primary profile for M2-M4 on the Mac. The EC2 protocol choice stays
  with the owner.

## M1 results (9 Dec)

75 training-repo tasks from pool200 (pilot20 excluded, stratified by repo; `mac/m1/README.md`) x 4
BF16 attempts = 300, same runtime and budgets as M0.

- Resolved 120/300 (40.0%). Stop reasons: submitted 210, context limit 29, turn limit 27, max tokens
  per turn 24, tool timeout 10. Median 61 turns, 13.4K output tokens.
- Malformed calls 0.002 per turn (truncated 24, misnested close 13), in line with M0's BF16 rate.
- Successes per task: 0 of 4 for 30 tasks, 1 for 8, 2 for 13, 3 for 10, 4 for 14.
- 37 tasks have at least 2 successes, 112 successful runs in all. These are the pool for M2 and M3.
  One of the 112 is excluded by the test-file tripwire, so M2 scores 111.

| repo | tasks | solved at least once | at least 2 successes |
|---|---|---|---|
| aiohttp | 6 | 4 | 4 |
| numpy | 15 | 8 | 7 |
| orange3 | 9 | 5 | 3 |
| pandas | 28 | 17 | 13 |
| pillow | 12 | 7 | 7 |
| tornado | 5 | 4 | 3 |

Run notes: 8 slots for the first 224 attempts and 6 after, to free memory. The run was paused six
times (five when the battery reached 20%, once on request) and resumed on mains power; attempts in
flight at a pause were discarded and rerun, so every record is a complete attempt. Slot count and
pauses do not change sampling, but they make M1's wall time and energy unusable for comparisons, so
M1 reports no energy figures.

## Known limits

- One machine: every stage is serial with the others, and thermal throttling over days may shift
  joules per token. A fixed calibration attempt should be re-measured at the start of each stage.
- Power is low: tens of held-out tasks detect only large effects.
- Docker under Rosetta inflates tool seconds, which are not GPU energy but do add wall time and
  system energy. GPU and system joules are reported separately.

## Files

All scripts run from the repo root; outputs go under `outputs/` (git-ignored).

- `mac/m0/convert_m0.py`: the M0 runner folder to `outputs/attempts/m0_pilot20.jsonl`, `.npz`
  episodes and the run-level energy summary `outputs/energy/m0_pilot20.json`. Tested by
  `tests/test_mac_convert_m0.py`. Needs #20 (and #8).
- `mac/m0/check_readers.py`, `mac/m2/check_readers.py`: load converted records with the readers of
  #6, #7, #13, #14 and #15.
- `mac/m1/select_m1.py`, `mac/m1/m1_tasks.json`, `mac/m1/run_m1.sh`, `mac/m1/README.md`: the M1
  task draw (#3) and launcher.
- `mac/m2/convert_m1.py`: `convert_m0.py` for M1 (BF16 only, one energy block, list pool200, slots
  allowed to change mid-run), giving `outputs/attempts/m1_pool.jsonl`.
- `mac/m2/score_q3.py`, `mac/m2/run_score.sh`: KL scoring of the M1 pool at Q3_K_M only with #12's
  `score_pool` and #11's helper, power-guarded.
- `mac/m2/select_m2.py`: the random, fewest_turns and qtrace picks with #14's `select`.
- `mac/m2/d2_analysis.py`: the D2 check (score spread within and across tasks, pick agreement, rank
  correlation with turns and tokens, context length of the picks). numpy only.
