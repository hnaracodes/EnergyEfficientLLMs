"""One attempt end to end, written as the issue #1 attempt record plus its episode .npz.

Records go to <out>/<run_id>.jsonl, one line per attempt, and episodes to <out>/<run_id>/<attempt_id>.npz;
episode_path is relative to the attempts file's folder, as the readers resolve it. An infrastructure fault
(server or container crash) still writes a record, with end_reason "error", grading null and whatever ran before
the fault, under its own attempt_id; the caller reruns the attempt fresh. The readers drop "error" rows.

Energy: counter readings bracket the episode container's lifetime (begin through finalize; grading runs in its
own container and is not included) and every generation and tool window. Joules are derived only when
attributable, which is concurrency 1; the raw readings and timestamps are always logged (docs/04).
"""

import dataclasses
import datetime
import hashlib
import os
import time
import traceback

import numpy as np

from qtrace.agent.episode import SAMPLER, Episode, InfraFault, run_episode

DIFF_CHARS = 100_000  # final diff kept in the record; the full diff is graded


def attempt_seed(task_id, index):
    """Same seed for a (task, attempt) under every profile, so profiles are paired draws."""
    return int.from_bytes(hashlib.sha256(f"{task_id}:{index}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def attempt_key(run_id, profile, task_id, index):
    return f"{run_id}__{profile}__{task_id.replace('/', '_').replace(':', '_')}__{index}"


def _read(counter):
    return None if counter is None else counter.read_joules()


def _cpu(runtime):
    try:
        return runtime.cpu_seconds()
    except Exception:  # the container is gone; an error record only
        return None


def run_attempt(*, task, profile, index, try_index, run, tpl, complete, runtime, slot, wall_cap_s, counter=None,
                log=None):
    """Run one attempt and return (record, retry). retry is true for an infrastructure fault.

    run: the run-level fields every record carries (run_id, list, runtime, runtime_commit, model, concurrency,
    profile_file_sha256 and the rest; see scripts/p0_run_attempts.py) plus "out_dir" and "idle_w_ref".
    """
    t0 = time.time()
    started = datetime.datetime.fromtimestamp(t0, datetime.UTC).isoformat(timespec="seconds")
    seed = attempt_seed(task["docker_image"], index)
    attributable = run["concurrency"] == 1
    ep, diff, diff_error, grading, error, retry, cpu = Episode(), b"", None, None, None, False, None
    c_start = _read(counter)
    try:
        runtime.begin()
        ep.seq = tpl.encode(tpl.initial(runtime.context()))
        run_episode(ep, tpl, complete, runtime, slot=slot, seed=seed, t0=t0, wall_cap_s=wall_cap_s, counter=counter,
                    attributable=attributable, log=log)
        cpu = runtime.cpu_seconds()
        if cpu is None:  # the readers need a real number on every kept record; 0.0 would bias the CPU term
            raise RuntimeError("container CPU seconds unreadable (no usage_usec in cpu.stat)")
        diff, diff_error = runtime.finalize()
    except InfraFault as e:
        error, retry = str(e), True
    except Exception as e:  # a harness bug: recorded, not retried in this run
        error = f"harness error: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
    finally:
        if error is not None and cpu is None:
            cpu = _cpu(runtime)
        runtime.stop()
    c_end, t_end_episode = _read(counter), time.time()
    t_grade = time.time()
    if error is None:
        try:
            grading = runtime.verify(diff, diff_error, submitted=ep.end_reason == "submitted")
        except InfraFault as e:
            error, retry = str(e), True
        except Exception as e:
            error = f"harness error in grading: {type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}"
    aid = attempt_key(run["run_id"], profile, task["docker_image"], index)
    if error is not None:
        ep.end_reason, grading = "error", None
        aid += f"__error{int(t0 * 1000)}"  # its own id: the rerun keeps the plain one
    rel = f"{run['run_id']}/{aid}.npz"
    path = os.path.join(run["out_dir"], rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **ep.arrays())
    text = diff.decode("utf-8", errors="replace")
    t_end = time.time()
    per_turn = ep.per_turn
    rec = {
        "attempt_id": aid, "run_id": run["run_id"], "task_id": task["docker_image"], "list": run["list"],
        "repo": task["repo_name"], "profile": profile, "attempt": index, "try_index": try_index, "seed": seed,
        **{k: v for k, v in run.items() if k not in ("run_id", "list", "out_dir", "idle_w_ref")},
        "sampler": dict(SAMPLER), "image_digest": runtime.image_digest,
        "resolved": bool(ep.end_reason == "submitted" and grading is not None and grading.resolved),
        "end_reason": ep.end_reason, "budget": ep.budget,
        "grading": None if grading is None else dataclasses.asdict(grading), "error": error,
        "turns": len(per_turn), "tool_calls": ep.tool_calls, "repairs": ep.repairs, "malformed": dict(ep.malformed),
        "malformed_raw": ep.malformed_raw, "tokens": dict(ep.tokens), "per_turn": per_turn,
        "gen_seconds": sum(t["gen_s"] for t in per_turn),
        "tool_seconds": sum(t["tool_s"] for t in per_turn),  # exactly the per-turn sum, in turn order (issue #1)
        "wall_seconds": round(t_end - t0, 3), "setup_seconds": runtime.setup_seconds,
        "grade_seconds": round(t_end - t_grade, 3), "container_cpu_seconds": cpu if cpu is not None else 0.0,
        "energy": {"gpu_j": c_end - c_start if attributable and c_start is not None and c_end is not None else None,
                   "attributable": attributable, "counter_start": c_start, "counter_end": c_end,
                   "t_start": round(t0, 3), "t_end": round(t_end_episode, 3), "idle_w_ref": run["idle_w_ref"]},
        "max_context": len(ep.seq), "server_sampler": ep.server_sampler, "span_map_failures": ep.span_map_failures,
        "final_diff": text[:DIFF_CHARS], "final_diff_chars": len(text), "started_at": started, "episode_path": rel,
    }
    return rec, retry
