# M1: BF16 candidate pool at Mac scale

Stage M1 of docs/07_mac_scale.md (P0b-lite): BF16 sampling on training-repo tasks, 4 attempts per
task, to collect successful trajectories (full token sequences, run-level energy) for M2 scoring and
M3 SFT. It ran the local runner (`proxy_pilot/run_proxy.py`, which #20 ports to
`scripts/p0_run_attempts.py`) unchanged, with the same GGUF, llama.cpp commit, prompt, budgets and
sampler as M0. Prepared 5 Dec 2026, run 6-9 Dec.

## Files

- `select_m1.py`: draws the task list and writes `m1_tasks.json` (the format of `pilot20.json`).
- `m1_tasks.json`: the 75 M1 tasks.
- `run_m1.sh`: the launcher.

## Task-selection rule

- Source: `data/task_lists/pool200.json` (#3), which docs/04 draws from the 6 pool repos (pandas,
  numpy, pillow, orange3, aiohttp, tornado) after excluding `inrepo_test`. The 4 held-out repos
  (scrapy, pyramid, datalad, coveragepy) are never in it; `select_m1.py` asserts that no M1 task is
  in `heldout691` and that every task's repo is a pool repo.
- Excluded: the 20 `pilot20` tasks, which already have 4 BF16 attempts each from M0 (28/80
  resolved, 11 tasks with at least 2 successes). They are pool200 tasks, so they count toward the
  M1 pool; M2 can read both runs.
- Draw: 75 of the remaining 180, stratified by repo in proportion to its size, with docs/04's own
  code (`qtrace.tasklists.stratified_sample`: largest-remainder allocation, seeded per repo), seed
  string `20261119:m1`. 75 x 4 = 300 attempts fit a 48 h budget.
- Not filtered by image size: the per-repo spread is small except for orange3 and pandas, and a
  size cut would drop exactly those (newer, heavier) commits, which would bias the pool. Disk was
  handled by raising the Docker disk limit instead.
- 6 of the 75 are also in `energy_subrun15` (M0b). docs/04 draws that sub-run from pool200 so its
  coefficients can rank pool runs, so the overlap is allowed.

| repo | pool200 | minus pilot20 | M1 | compressed GB | est. on-disk GB |
|---|---|---|---|---|---|
| aiohttp | 15 | 13 | 6 | 2.9 | 7.2 |
| numpy | 40 | 36 | 15 | 8.7 | 21.0 |
| orange3 | 25 | 22 | 9 | 11.6 | 28.1 |
| pandas | 74 | 67 | 28 | 25.6 | 62.3 |
| pillow | 32 | 29 | 12 | 7.3 | 17.7 |
| tornado | 14 | 13 | 5 | 1.8 | 4.3 |
| total | 200 | 180 | 75 | 57.8 | 140.6 |

Compressed sizes are the amd64 sizes from the Docker Hub tag API. On-disk estimate: compressed size
x 2.43, the ratio of `docker image inspect` size to Hub's compressed size over the 20 pilot20 images
(per image 2.04-2.75; the 20 take 40.5 GB). Images of the same repo do not share layers in practice
(`docker system df` total equals the sum of image sizes). Largest single images: orange3 up to 1.92
GB compressed (about 4.7 GB on disk), pandas up to 1.44 GB. With the 24 images already present
taking 43 GB of a 64 GB Docker VM disk, M1 needed the disk limit raised to at least about 220 GB
(141 GB of images plus headroom for running containers and pulls).

## Expected time

300 BF16 attempts at 6-7 per hour (M0, 8 slots, Low Power Mode) is 43-50 h of runtime, plus 4 min
of idle baselines. M0's BF16 mean wall per attempt by repo (minutes): tornado 36, pillow 52, pandas
104, orange3 131, aiohttp 176, numpy 177.

## Launch

```sh
# pre-pull every image in m1_tasks.json first (run_m1.sh refuses if one is missing)
RUNNER=<proxy_pilot folder> caffeinate -is mac/m1/run_m1.sh > runs_m1.log 2>&1
```

`run_m1.sh` does, in order: refuse unless `pmset -g batt` reports `AC Power`; refuse if any M1
image is missing; start `qtrace.energy_mac.logger` (#21) into `runs/energy.jsonl`; 2-minute idle
baseline; `run_proxy.py --profiles BF16 --task-list mac/m1/m1_tasks.json --attempts 4 --slots 6`;
2-minute idle baseline; `summarize.py` into `runs/summary.txt`. Rerun it to resume. Use `caffeinate
-is` and keep the lid open or the Mac on mains with clamshell support: M0 slept
repeatedly in clamshell on battery. Afterwards check `pmset -g log` for any battery or sleep period inside the
run window.

## Change on 7 Dec

From attempt 225 on (224 done at 8 slots), M1 ran at 6 slots instead of 8 so the laptop could be
used alongside it; `run_m1.sh` has the 6. The KV cache is 32 KiB per token (8 full-attention layers
x 4 KV heads x 256 x K+V x f16), so 8 x 64K slots reserve 16 GiB and 6 reserve 12 GiB. Slot count
does not change sampling; it only changes wall time per attempt and the run-level energy split.
