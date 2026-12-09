"""Copy of mac/m0/convert_m0.py for M1: BF16 only, one energy block, list pool200, and slots
may change mid-run (8 -> 6 on 7 Dec; each record keeps its own concurrency). Otherwise unchanged.

    python mac/m2/convert_m1.py --src <runner>/m1/runs --tasks-file <runner>/m1/tasks.jsonl \
        --run-log <run_m1.sh stdout> --tokenizer <Qwen3.5-4B folder>

Run from the repo root with the harness (#20, which needs #8) importable.

Original docstring:
Convert the M0 pilot's local records into issue #1 attempt records, .npz episodes and run-level energy.

    python mac/m0/convert_m0.py ...

Reads, never writes, the proxy_pilot run folder (attempts.jsonl, episodes/*.json.gz, infra_faults.jsonl,
energy.jsonl) while M0 may still be appending to it: a last line without its newline is a write in progress and
is skipped. Every run regenerates OUT/attempts/<run_id>.jsonl, OUT/attempts/<run_id>/<attempt_id>.npz and
OUT/energy/<run_id>.json from scratch.

The writer is the harness's (feat/r2e-harness on PYTHONPATH): Episode.arrays() for the .npz, its parser and
_mark_calls for tool_call_positions and command_spans, _turn_record for per_turn, attempt_key, attempt_seed,
SAMPLER and Grading. What the local runner recorded differently:
- stop_reason maps to end_reason plus budget as the harness writes them (per-turn cap and tool timeout are
  turn_limit), and the malformed categories to issue #1's names.
- The runner graded every attempt; the record follows the owner's table (only submitted attempts are graded,
  the rest get zero counts and grading_error "not_submitted"). The runner's test result for every attempt is
  kept in m0.test_grading.
- tools[].output_chars is the raw output's byte length (the runner's "chars"), not decoded characters.
- energy.t_end is the runner's t_end minus grade_s, the moment before final_diff; the harness reads its counter
  after finalize, a few seconds later. image_digest is null: the runner did not record it.
- infra_faults.jsonl lines become end_reason "error" records with an empty episode, as the readers expect.

Energy: M0 ran 8 attempts at once on one llama-server, so nothing is attributable per attempt (attributable
false, gpu_j and per-turn joules null). The counter fields hold the energy_mac logger's cumulative GPU joules
(CLPC), linearly interpolated at each timestamp. The run-level figures are in OUT/energy/<run_id>.json: per
profile block (M0 interleaves the profiles in two rounds, BF16 -> Q4_K_M -> Q3_K_M then the reverse) the GPU,
package and GPU+DRAM+DCS joules between the block's first generation start and last generation end, the idle
reference from the 2-minute idle windows at both ends of the run, and joules per attempt and per resolved attempt
(the block's non-error records and its resolved ones; energy spent on infrastructure faults stays in the block),
raw and idle-subtracted. A record's round is the last "round N" line of the run log (run_m0.sh's stdout) before
it started, so an attempt rerun in a later round is counted where it ran; without the log it is attempt // 2 + 1.
Only SoC counters are used, which lead PSTR by about 1.9 s but need no lag shift themselves (energy_mac).

System sleep: the Mac slept with its lid closed on battery during M0 (pmset log), which pauses the runner, the
server, Docker and the logger alike and leaves gaps in energy.jsonl. The CLPC counters keep counting through
sleep, so joules across a gap are kept; a gap whose package power is below SLEEP_W is counted as sleep, its
seconds are left out of the idle subtraction, and each record and block reports them (sleep_s), since sleep
also inflates gen_s, tool_s and wall_seconds.
"""

import argparse
import bisect
import dataclasses
import datetime
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo root, for qtrace

from qtrace.agent.attempt import attempt_key, attempt_seed
from qtrace.agent.episode import (
    MALFORMED,
    MAX_TOKENS_PER_TURN,
    SAMPLER,
    Episode,
    Template,
    _mark_calls,
    _turn_record,
    parse,
)
from qtrace.agent.r2e_grade import Grading, touched_test_files

LLAMA_COMMIT = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"  # proxy_pilot/run_proxy.py; records keep the first 9
TENSOR_TABLE = "data/quant_tables/qwen3.5-4b_b1b770d9.json"  # check_gguf.py found 0 type differences (README)
WALL_CAP_S = 8 * 3600  # run_m0.sh uses run_proxy.py's default --wall-cap-h 8
PROFILES = ("BF16",)  # M1 samples BF16 only
ATTEMPTS = 4
ROUND_SIZE = 4  # M1 has no rounds: one block of all 4 attempts per task
IDLE_S, IDLE_TRIM_S = 120.0, 10.0  # run_m0.sh sleeps 120 s before the first and after the last attempt
MAX_GAP_S = 5.0  # 10 logger intervals
SLEEP_W = 0.5  # package watts; awake idle is about 3 W on the M5 Pro, a sleeping one a few mW
STOP = {"submitted": ("submitted", None), "turn_limit": ("turn_limit", "turns"),
        "context_limit": ("context_limit", "context"), "max_tokens_per_turn": ("turn_limit", "max_tokens_per_turn"),
        "tool_timeout": ("turn_limit", "tool_timeout"), "infra_timeout": ("infra_timeout", "wall_clock")}
CATEGORY = dict(zip(("misnested_close", "wrong_name", "text_after_call", "truncated", "no_call"), MALFORMED,
                    strict=True))
KEYS = ("gpu", "package", "gpu+dram+dcs")


def read_lines(path):
    """JSON lines of a file another process appends to; a last line without its newline is still being written."""
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.split("\n")
    lines.pop()  # "" after the final newline, or the partial line
    return [json.loads(x) for x in lines if x.strip()]


class Counter:
    """Cumulative joules from energy.jsonl, linearly interpolated; None outside the logged span.

    A gap is two consecutive rows more than MAX_GAP_S apart (the logger samples every 0.5 s). The counters are
    int64 totals, so the joules across a gap are right whatever caused it; a gap with less than SLEEP_W of
    package power is a system sleep, and its seconds are reported and kept out of idle subtraction.
    """

    def __init__(self, rows):
        self.rows = [r for r in rows if "t" in r]
        self.t = [r["t"] for r in self.rows]
        self.start = next((r["start"] for r in rows if "start" in r), self.t[0] if self.t else None)
        self.sleeps = [(a["t"], b["t"]) for a, b in zip(self.rows, self.rows[1:])
                       if (dt := b["t"] - a["t"]) > MAX_GAP_S and b["j"]["package"] - a["j"]["package"] < SLEEP_W * dt]

    def sleep_seconds(self, t0, t1):
        return round(sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in self.sleeps), 3)

    def at(self, t, key="gpu"):
        if t is None or not self.t or not self.t[0] <= t <= self.t[-1]:
            return None
        i = bisect.bisect_left(self.t, t)
        b = sum(self.rows[i]["j"][k] for k in key.split("+"))
        if self.t[i] == t:
            return round(b, 3)
        a = sum(self.rows[i - 1]["j"][k] for k in key.split("+"))
        t0, t1 = self.t[i - 1], self.t[i]
        return round(a + (b - a) * (t - t0) / (t1 - t0), 3)

    def joules(self, t0, t1, key):
        a, b = self.at(t0, key), self.at(t1, key)
        return None if a is None or b is None else round(b - a, 3)


def run_markers(path):
    """{"round": [(t, n), ...], "idle_end": t or None} from run_m0.sh's stdout, or None without the file."""
    if not path.exists():
        return None
    rounds, idle_end = [], None
    for line in path.read_text().splitlines():
        m = re.fullmatch(r"(round (\d+)|idle baseline end) (\S+)", line.strip())
        if m:
            t = datetime.datetime.fromisoformat(m.group(3)).timestamp()
            if m.group(2):
                rounds.append((t, int(m.group(2))))
            else:
                idle_end = t
    return {"round": sorted(rounds), "idle_end": idle_end}


def round_of(rec, markers):
    if markers and markers["round"]:
        started = [n for t, n in markers["round"] if t <= rec["energy"]["t_start"]]
        if started:
            return started[-1]
    return rec["attempt"] // ROUND_SIZE + 1


def iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.UTC).isoformat(timespec="seconds")


def convert_turns(src_turns, tokens, spans, tpl, counter):
    """(per_turn, Episode, parser mismatches) for one attempt."""
    ep = Episode(seq=list(tokens), turn_spans=[list(s) for s in spans])
    ep.tool_response_spans = [[spans[i][1], spans[i + 1][0]] for i in range(len(spans) - 1)]
    if spans and len(tokens) > spans[-1][1]:  # the response appended just before a budget ended the attempt
        ep.tool_response_spans.append([spans[-1][1], len(tokens)])
    per_turn, mismatches = [], []
    for i, (st, (s, e)) in enumerate(zip(src_turns, spans, strict=True)):
        if "gen_t0" not in st:
            raise ValueError(f"turn {i} has no gen_t0/gen_t1; only runs after those fields were added convert")
        new, gen = s if i == 0 else s - spans[i - 1][1], tokens[s:e]
        r = {"stop_type": st["stop_type"],
             "timings": {k: st[k] for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_ms")}}
        tg = (st["gen_t0"], st["gen_t1"])
        t = _turn_record(st["turn"], st["n_predict"], r, gen, new, s, tg, (counter.at(tg[0]), counter.at(tg[1]), None))
        calls = st.get("calls", [])
        t["tools"] = [{"command": c["command"], "exit_code": c["exit"], "seconds": c["seconds"],
                       "output_chars": c["chars"], "output_truncated": c["truncated"],
                       "fingerprint": c["fingerprint"]} for c in calls]
        if calls:
            t.update(tool_s=round(sum(c["seconds"] for c in calls), 3), tool_counter_start=counter.at(calls[0]["t0"]),
                     tool_counter_end=counter.at(calls[-1]["t0"] + calls[-1]["seconds"]))
        t["submit"] = bool(st.get("submit"))
        if st["stop_type"] != "eos":
            t["malformed"] = "truncated_call" if st["n_predict"] == MAX_TOKENS_PER_TURN else None
        else:
            t["malformed"] = CATEGORY.get(st.get("malformed"))
            text = tpl.decode(gen[:-1])
            p = parse(text)
            if p.category != t["malformed"]:
                mismatches.append({"turn": i, "runner": t["malformed"], "harness": p.category})
            if p.category is None:
                _mark_calls(ep, tpl, gen[:-1], text, p.calls, s)
        per_turn.append(t)
    return per_turn, ep, mismatches


def token_totals(per_turn):
    cached = [t["server_reported_cached"] for t in per_turn]
    return {"output": sum(t["output_tokens"] for t in per_turn),
            "input_uncached": sum(t["input_uncached"] for t in per_turn),
            "input_cached": sum(t["input_cached"] for t in per_turn),
            "server_reported_cached": None if None in cached else sum(cached)}


def grading_of(src, diff):
    """The owner's table: graded only when submitted; a broken git gives zero counts and its error."""
    err = src["grading_error"]
    if err is not None and err.startswith("final_diff failed"):
        return Grading(False, 0, 0, 0, 0, grading_error=err)
    if not src["submitted"]:
        return Grading(False, 0, 0, 0, 0, test_files_touched=bool(touched_test_files(diff.encode())),
                       grading_error="not_submitted")
    return Grading(src["graded_resolved"], src["f2p_ok"], src["f2p_total"], src["p2p_ok"], src["p2p_total"],
                   tests_timed_out=src["tests_timed_out"], test_files_touched=src["test_files_touched"],
                   grading_error=err)


def save_episode(out_dir, rel, ep):
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **ep.arrays())


def convert_record(src, task, run, src_dir, out_dir, tpl, counter, idle_w):
    with gzip.open(src_dir / "episodes" / Path(src["tokens_path"]).name, "rt") as f:
        side = json.load(f)
    per_turn, ep, mismatches = convert_turns(side["turns"], side["tokens"], side["model_spans"], tpl, counter)
    tokens = token_totals(per_turn)
    expect = {"output": src["output_tokens"], "input_uncached": src["ideal_uncached"],
              "input_cached": src["ideal_cached"]}
    if any(tokens[k] != v for k, v in expect.items()) or len(per_turn) != src["turns"]:
        raise ValueError(f"{side['record_key']}: token counts {tokens} do not match the runner's {expect}")
    tid, profile, index = src["task_id"], src["profile"], src["attempt"]
    sent = {("repetition_penalty" if k == "repeat_penalty" else k): v for k, v in src["sampler"].items()}
    if src["seed"] != attempt_seed(tid, index) or any(sent.get(k) != v for k, v in SAMPLER.items()):
        raise ValueError(f"{side['record_key']}: seed or sampler differs from the harness")
    end_reason, budget = STOP[src["stop_reason"]]
    g = grading_of(src, side["diff"])
    resolved = end_reason == "submitted" and g.resolved
    if resolved != src["resolved"]:
        raise ValueError(f"{side['record_key']}: resolved {resolved} but the runner wrote {src['resolved']}")
    aid = attempt_key(run["run_id"], profile, tid, index)
    rel = f"{run['run_id']}/{aid}.npz"
    save_episode(out_dir, rel, ep)
    t_end = src["t_end"] - src["grade_s"]
    rec = {
        "attempt_id": aid, "run_id": run["run_id"], "task_id": tid, "list": run["list"], "repo": task["repo_name"],
        "profile": profile, "attempt": index, "try_index": src["infra_retries"], "seed": src["seed"],
        **run["fields"], "concurrency": src["slots"], "profile_file": src["gguf"],
        "profile_file_sha256": run["sha256"].get(src["gguf"]), "sampler": dict(SAMPLER), "image_digest": None,
        "resolved": resolved, "end_reason": end_reason, "budget": budget, "grading": dataclasses.asdict(g),
        "error": None, "turns": len(per_turn), "tool_calls": src["tool_calls"], "repairs": src["repairs"],
        "malformed": {CATEGORY[k]: v for k, v in src["malformed"].items()},
        "malformed_raw": [{**m, "category": CATEGORY[m["category"]]} for m in src["malformed_raw"]],
        "tokens": tokens, "per_turn": per_turn, "gen_seconds": sum(t["gen_s"] for t in per_turn),
        "tool_seconds": sum(t["tool_s"] for t in per_turn), "wall_seconds": src["wall_s"],
        "setup_seconds": src["setup_s"], "grade_seconds": src["grade_s"],
        "container_cpu_seconds": src["container_cpu_s"] if src["container_cpu_s"] is not None else 0.0,
        "energy": {"gpu_j": None, "attributable": False, "counter_start": counter.at(src["t_start"]),
                   "counter_end": counter.at(t_end), "t_start": src["t_start"], "t_end": round(t_end, 3),
                   "idle_w_ref": idle_w},
        "max_context": src["max_context"], "server_sampler": src["server_sampler"],
        "span_map_failures": ep.span_map_failures, "final_diff": src["final_diff"],
        "final_diff_chars": src["final_diff_chars"], "started_at": iso(src["t_start"]), "episode_path": rel,
        "m0": {"source": src["tokens_path"], "parser_mismatches": mismatches,
               "sleep_s": counter.sleep_seconds(src["t_start"], src["t_end"]),
               "test_grading": {k: src[k] for k in ("graded_resolved", "f2p_ok", "f2p_total", "p2p_ok", "p2p_total",
                                                    "tests_timed_out", "test_files_touched", "grading_error")}},
    }
    return rec


def error_record(fault, task, run, out_dir, idle_w):
    """An infrastructure fault or harness error from infra_faults.jsonl, shaped as the harness writes it."""
    tid, profile, index = fault["task_id"], fault["profile"], fault["attempt"]
    t0 = datetime.datetime.fromisoformat(fault["at"]).timestamp()
    aid = attempt_key(run["run_id"], profile, tid, index) + f"__error{int(t0 * 1000)}"
    rel = f"{run['run_id']}/{aid}.npz"
    save_episode(out_dir, rel, Episode())
    gguf = f"qwen3.5-4b-nomtp-{profile}.gguf"  # run_proxy.py's GGUF names
    return {
        "attempt_id": aid, "run_id": run["run_id"], "task_id": tid, "list": run["list"], "repo": task["repo_name"],
        "profile": profile, "attempt": index, "try_index": fault["try_"], "seed": attempt_seed(tid, index),
        **run["fields"], "concurrency": run["slots"], "profile_file": gguf,
        "profile_file_sha256": run["sha256"].get(gguf), "sampler": dict(SAMPLER), "image_digest": None,
        "resolved": False, "end_reason": "error", "budget": None, "grading": None, "error": fault["error"],
        "turns": 0, "tool_calls": 0, "repairs": 0, "malformed": dict.fromkeys(MALFORMED, 0), "malformed_raw": [],
        "tokens": {"output": 0, "input_uncached": 0, "input_cached": 0, "server_reported_cached": 0},
        "per_turn": [], "gen_seconds": 0, "tool_seconds": 0, "wall_seconds": None, "setup_seconds": None,
        "grade_seconds": None, "container_cpu_seconds": 0.0,
        "energy": {"gpu_j": None, "attributable": False, "counter_start": None, "counter_end": None,
                   "t_start": round(t0, 3), "t_end": round(t0, 3), "idle_w_ref": idle_w},
        "max_context": 0, "server_sampler": None, "span_map_failures": 0, "final_diff": "", "final_diff_chars": 0,
        "started_at": fault["at"], "episode_path": rel, "m0": {"traceback": fault.get("traceback")},
    }


def idle_windows(counter, src_records, expected, idle_end=None):
    """[t0, t1] of the idle window at the start, and at the end once all `expected` attempts are recorded.

    The end window starts at run_m0.sh's "idle baseline end" line when the run log has one (the server is
    stopped by then), else at the last attempt's end. Watts are over the awake seconds only.
    """
    wins = {}
    if counter.start is not None:
        first = min((r["t_start"] for r in src_records), default=counter.start + IDLE_S)
        wins["start"] = (counter.start + IDLE_TRIM_S, min(counter.start + IDLE_S, first) - IDLE_TRIM_S)
    if src_records and len(src_records) >= expected:
        last = idle_end if idle_end is not None else max(r["t_end"] for r in src_records)
        wins["end"] = (last + IDLE_TRIM_S, last + IDLE_S - IDLE_TRIM_S)
    out = {}
    for name, (a, b) in wins.items():
        j = {k: counter.joules(a, b, k) for k in KEYS}
        awake = b - a - counter.sleep_seconds(a, b)
        if awake > 0 and None not in j.values():
            out[name] = {"t0": round(a, 3), "t1": round(b, 3), "seconds": round(awake, 3),
                         "w": {k: round(v / awake, 4) for k, v in j.items()}}
    secs = sum(w["seconds"] for w in out.values())
    ref = {k: round(sum(w["w"][k] * w["seconds"] for w in out.values()) / secs, 4) for k in KEYS} if secs else None
    return out, ref


def per_attempt(j, idle_j, n, n_res):
    def div(x, d):
        return None if x is None or not d else round(x / d, 3)
    net = None if j is None or idle_j is None else j - idle_j
    return {"j": j, "j_idle_subtracted": None if net is None else round(net, 3),
            "j_per_attempt": div(j, n), "j_per_resolved": div(j, n_res),
            "j_per_attempt_idle_subtracted": div(net, n), "j_per_resolved_idle_subtracted": div(net, n_res)}


def blocks(records, counter, idle_ref, n_tasks, markers=None):
    """Run-level joules per (profile, round) block and per profile; the readers' per-attempt fields stay null."""
    by = defaultdict(list)
    for r in records:
        if r["end_reason"] != "error":
            by[(r["profile"], round_of(r, markers))].append(r)
    out, totals = [], defaultdict(lambda: defaultdict(float))
    for (profile, rnd), rs in sorted(by.items()):
        turns = [t for r in rs for t in r["per_turn"]]
        if not turns:
            continue
        t0, t1 = min(t["gen_t_start"] for t in turns), max(t["gen_t_end"] for t in turns)
        n, n_res = len(rs), sum(r["resolved"] for r in rs)
        sleep = counter.sleep_seconds(t0, t1)
        b = {"profile": profile, "round": rnd, "attempts": n, "resolved": n_res,
             "complete": n == ROUND_SIZE * n_tasks, "t0": t0, "t1": t1, "seconds": round(t1 - t0, 3),
             "sleep_s": sleep}
        for k in KEYS:
            j = counter.joules(t0, t1, k)
            idle_j = None if idle_ref is None else idle_ref[k] * (t1 - t0 - sleep)  # asleep, nothing idles
            b[k] = per_attempt(j, idle_j, n, n_res)
            tot = totals[profile]
            tot[f"{k}_j"] += j if j is not None else float("nan")
            tot[f"{k}_idle_j"] += idle_j if idle_j is not None else float("nan")
        totals[profile]["attempts"] += n
        totals[profile]["resolved"] += n_res
        out.append(b)
    prof = {}
    for p, tot in totals.items():
        n, n_res = int(tot["attempts"]), int(tot["resolved"])

        def num(x):
            return None if math.isnan(x) else round(x, 3)
        prof[p] = {"attempts": n, "resolved": n_res,
                   **{k: per_attempt(num(tot[f"{k}_j"]), num(tot[f"{k}_idle_j"]), n, n_res) for k in KEYS}}
    return out, prof


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="the local runner's M1 run folder (m1/runs)")
    ap.add_argument("--tasks-file", type=Path, required=True, help="the runner's R2E-Gym-Subset rows (tasks.jsonl)")
    ap.add_argument("--task-list", type=Path, default=Path("mac/m1/m1_tasks.json"))
    ap.add_argument("--tokenizer", type=Path, default=os.environ.get("QTRACE_QWEN35_4B"),
                    required="QTRACE_QWEN35_4B" not in os.environ,
                    help="a Qwen/Qwen3.5-4B folder (default $QTRACE_QWEN35_4B)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--run-id", default="m1_pool")
    ap.add_argument("--list", default="pool200", help="record list name; every M1 task was drawn from pool200")
    ap.add_argument("--run-log", type=Path, required=True, help="run_m1.sh's stdout (runs_m1.log)")
    args = ap.parse_args(argv)
    markers = run_markers(args.run_log or args.src.with_suffix(".log"))
    tasks = {r["docker_image"]: r for r in read_lines(args.tasks_file)}
    task_list = json.loads(args.task_list.read_text())
    src_records, faults = read_lines(args.src / "attempts.jsonl"), read_lines(args.src / "infra_faults.jsonl")
    counter = Counter(read_lines(args.src / "energy.jsonl"))
    sha_file = args.src / "gguf_sha256.json"
    sha = {k.split(":")[0].rsplit("/", 1)[-1]: v for k, v in json.loads(sha_file.read_text()).items()} \
        if sha_file.exists() else {}
    tpl = Template(args.tokenizer)
    expected = len(task_list["ids"]) * len(PROFILES) * ATTEMPTS
    windows, idle_ref = idle_windows(counter, src_records, expected, markers and markers["idle_end"])
    idle_w = None if idle_ref is None else idle_ref["gpu"]
    first = src_records[0] if src_records else None
    budgets = None if first is None else {
        "ctx": first["ctx"], "max_turns": first["max_turns"], "max_tokens_per_turn": first["max_tokens_per_turn"],
        "tool_timeout_s": first["tool_timeout_s"], "wall_cap_s": WALL_CAP_S}
    run = {"run_id": args.run_id, "list": args.list, "sha256": sha,
           "slots": None if first is None else first["slots"],
           "fields": {"runtime": "llama.cpp", "runtime_commit": LLAMA_COMMIT, "model": "Qwen/Qwen3.5-4B",
                      "grammar": False, "tensor_table_path": TENSOR_TABLE, "tokenizer_revision": tpl.revision,
                      "chat_template_sha256": tpl.chat_template_sha256, "budgets": budgets,
                      "container": None if first is None else first["container"],
                      "prompt": None if first is None else first["prompt"], "energy_backend": "mac"}}
    att_dir = args.out / "attempts"
    att_dir.mkdir(parents=True, exist_ok=True)
    records, seen = [], set()
    for src in src_records:
        same = (src["container"], src["prompt"]) == (first["container"], first["prompt"])  # slots went 8 -> 6
        if not LLAMA_COMMIT.startswith(src["llama_commit"]) or not same or src["ctx"] != budgets["ctx"]:
            raise ValueError(f"{src['task_id']} #{src['attempt']} {src['profile']}: run settings differ from "
                             "the first record's")
        rec = convert_record(src, tasks[src["task_id"]], run, args.src, att_dir, tpl, counter, idle_w)
        if rec["attempt_id"] in seen:
            raise ValueError(f"two records for {rec['attempt_id']}")
        seen.add(rec["attempt_id"])
        records.append(rec)
    records += [error_record(f, tasks[f["task_id"]], run, att_dir, idle_w) for f in faults]
    tmp = att_dir / f".{args.run_id}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in records))
    os.replace(tmp, att_dir / f"{args.run_id}.jsonl")
    blk, prof = blocks(records, counter, idle_ref, len(task_list["ids"]), markers)
    summary = {"run_id": args.run_id, "source": str(args.src), "counter": "energy_mac CLPC cumulative joules",
               "keys": list(KEYS), "attributable": False, "records": len(records),
               "errors": sum(r["end_reason"] == "error" for r in records), "expected_attempts": expected,
               "log_span": [counter.t[0], counter.t[-1]] if counter.t else None,
               "sleeps": [[a, b, round(b - a, 3)] for a, b in counter.sleeps],
               "run_log_rounds": markers and markers["round"],
               "idle_windows": windows, "idle_w_ref": idle_ref, "blocks": blk, "profiles": prof,
               "parser_mismatches": sum(len(r["m0"].get("parser_mismatches", [])) for r in records)}
    (args.out / "energy").mkdir(parents=True, exist_ok=True)
    (args.out / "energy" / f"{args.run_id}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("records", "errors", "idle_w_ref", "parser_mismatches")}))
    return summary


if __name__ == "__main__":
    main()
