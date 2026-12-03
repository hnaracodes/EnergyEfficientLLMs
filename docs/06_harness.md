# R2E-Gym harness

The attempt runner for P0 and later phases on R2E-Gym tasks: Qwen3.5-4B served by llama.cpp, one bash tool
in Qwen3.5's native XML call format, episodes stored as raw tokens, graded by R2E-Gym's own tests through
`qtrace/agent/r2e_grade.py`. `docs/04_p0_protocol.md` is the protocol; this page lists how the code maps to
it and where it departs from it. The code was first run as a local Mac pilot runner (Apple M5 Pro, 8 slots),
which passed a fidelity review against docs/04 before it was ported here.

## Files

- `qtrace/agent/episode.py`: prompt rendering through the HF chat template, the append-only token sequence,
  the XML call parser with docs/04's five malformed categories, repair inside `<tool_response>`, budgets.
- `qtrace/agent/runtime_r2e.py`: the R2E-Gym runtime, `begin / context / tool / finalize / verify` as docs/04
  names them: container setup, git history sanitizing, hidden tests, bash tool, final diff, grading.
- `qtrace/agent/server.py`: llama-server start (refuses a busy port, checks `/props` for the GGUF, the slot
  count and the 64K slot context), stop and restart, and the `/completion` call.
- `qtrace/agent/energy_counter.py`: cumulative joule counters, `nvml` (qtrace/energy.py) or `mac`
  (qtrace/energy_mac, imported only when asked for).
- `qtrace/agent/attempt.py`: one attempt end to end, written as the issue #1 record and its episode `.npz`.
- `scripts/p0_fetch_tasks.py`, `scripts/p0_run_attempts.py`: task rows, and the resumable multi-slot runner.

## Running

```sh
python scripts/p0_fetch_tasks.py data/task_lists/pilot20.json outputs/tasks/pilot20.jsonl
python scripts/p0_run_attempts.py --run-id pilot20_llama --task-list data/task_lists/pilot20.json \
    --tasks-file outputs/tasks/pilot20.jsonl --profiles BF16,Q4_K_M \
    --gguf BF16=PATH --gguf Q4_K_M=PATH --llama-server PATH --tokenizer QWEN35_4B_DIR \
    --attempts 1 --slots 16 --energy nvml
```

Rerun the same command to resume; a last line cut short by a SIGKILL or power loss is moved to
`<run_id>.jsonl.partial` first, and that attempt is rerun. `--run-id` takes letters, digits, `_` and `-` only,
since the readers take the run id back from the file name. Tests use a scripted server and a fake container:
`QTRACE_QWEN35_4B=DIR [QTRACE_INTEGRATION_TREE=DIR] python -m pytest -q tests/test_r2e_harness.py`.

## Output

`outputs/attempts/<run_id>.jsonl`, one issue #1 record per attempt, and
`outputs/attempts/<run_id>/<attempt_id>.npz` with `input_ids` (int32), `model_mask` (bool, true exactly on
sampled tokens, each turn's `<|im_end|>` included), `tool_call_positions` (the `<tool_call>` token of every
parsed call), and int32 `[n, 2]` spans: `command_spans` (bash command values), `turn_spans` (each
generation) and `tool_response_spans` (everything the harness appended after a turn). `episode_path` is
relative to the attempts file's folder.

Beyond the agreed fields, records carry `attempt` (the index), `try_index`, `budget` (the exact limit hit),
`error`, `malformed_raw` (the raw text of every failed parse), `server_sampler` (what llama-server echoed),
per-turn server timings and per-call tool details (`tools`), `setup_seconds`, `grade_seconds`, `max_context`,
`final_diff` (first 100,000 characters) and `final_diff_chars`. An infrastructure fault writes an
`end_reason: "error"` record with `grading: null` under its own attempt id, and the attempt is rerun fresh
up to 3 times; resuming retries attempts that have only error records.

## Deviations from docs/04 and paper-2

1. Prompt: mantra-energy paper-2's, which is public (stephen122204/mantra-energy@ea88f6f):
   `agent_protocol.SYSTEM` as the system message, `swebench_workload.PROMPT` with the repo name, the first
   12 characters of HEAD and the issue, then "You have 100 turns.". The issue text is R2E-Gym's
   `[ISSUE]...[/ISSUE]` body, as R2E-Gym's own `get_task_instruction` takes it.
2. Finish convention: paper-2's `submit_answer` function (declared after `bash`, parameter `answer`). It must
   be the only call in its turn, so the model sees two functions and bash is the only action tool.
3. Call syntax: Qwen3.5's native XML (docs/04), not paper-2's JSON-in-`<tool_call>`. Tool results keep
   paper-2's JSON body (`status`, `turns_remaining`, `result: {exit_code, output, truncated, timed_out}`).
   Several calls in one turn run in order (paper-2 allowed up to 8; no cap here), so each per-turn record has
   a `tools` list where issue #1 sketched a single `tool`.
4. Malformed categories: `misnested_tag` also covers a call inside an unclosed `<think>`, `<function>` without
   `<tool_call>` and stray text between parameters; `wrong_name` also covers a repeated parameter, an empty
   command and `submit_answer` mixed with other calls; `truncated_call` is counted only at the per-turn cap;
   `no_call_no_answer` includes a completion with no `</think>`.
5. Per-turn cap 32,768 tokens: docs/04 fixes a cap but names no value; this is the model card's "adequate
   output length for most queries". A turn that reaches it is a `truncated_call` and ends the attempt.
6. End reasons: issue #1's enum has no value for the per-turn cap or the tool timeout, so both are written as
   `end_reason: "turn_limit"` with `budget` set to `max_tokens_per_turn` or `tool_timeout`.
7. Tool timeout: a call that runs the full 180 s ends the attempt (docs/04 lists it with the budgets); paper-2
   returned it to the model as `timed_out`. A command that exits 124 sooner (the model's own `timeout 30
   pytest`) is an ordinary result.
8. Sampler: docs/04's values. llama.cpp calls `repetition_penalty` `repeat_penalty`; the other llama.cpp
   samplers are pinned to neutral values. Seed per attempt = sha256(task:attempt), the same for every profile
   (paired draws); each turn's seed is sha256(seed:turn). Batched decoding with other slots makes runs
   non-reproducible bit for bit anyway.
9. Bash tool: stdout and stderr merged (the grader's `docker exec` helper), where paper-2 appended
   `[stderr]`. R2E-Gym's setup runs without its `uv pip install chardet` (no network).
10. Git history: refs and reflogs are deleted and the object store repacked and pruned, as paper-2 does for
    SWE-bench, so the fix commit is gone (checked with `git cat-file` on pandas 08895fa). R2E-Gym itself does
    no sanitizing. The images' `__pycache__` files were checked on pandas and numpy and match the pre-fix
    sources.
11. Grading follows the issue #1 table: only a submitted attempt is tested (`grade_fresh`, retried once). An
    attempt that hits a budget or the wall cap gets zero counts, `test_files_touched` from its final diff and
    `grading_error: "not_submitted"`. An agent that breaks git so no diff can be read is unresolved with
    `grading_error: "final_diff failed: ..."` and `test_files_touched: false`.
12. `gen_t_first_token` is `gen_t_end` minus the server's decode time (`timings.predicted_ms`): requests are
    not streamed, so the first token's arrival is not observed directly.
13. Energy: counters bracket each generation and each turn's tool calls; the attempt's `counter_start` and
    `counter_end` bracket the episode container's life (setup through final diff, grading excluded). Joules
    are derived only at concurrency 1 (`attributable`); raw readings are logged always. `idle_w_ref` comes
    from `--idle-w`. The idle readings file and the P0c 1 s metrics log are not written yet.
14. Wall cap 8 h per attempt by default (docs/04 suggests 2-3 h until the pilot measures it), logged as
    `infra_timeout`. It is a hang guard only: every request and docker call has its own timeout, and a tight
    cap would bind on BF16 (slower decode) first, a budget that differs by profile.
15. llama-server runs with `--cache-ram 0` (host-RAM prompt cache off) and without the web UI; every other
    setting is the pinned commit's default, the same for all profiles. Gradings run one at a time.

Not covered here: the SWE-bench Verified runtime (`verified100`, `pilot_verified3`), vLLM serving, the GGUF
tensor-table check before a run, and the replay check.
