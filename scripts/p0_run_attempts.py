"""Run R2E-Gym attempts of Qwen3.5-4B under llama.cpp profiles, one llama-server per profile (docs/04, P0).

    python scripts/p0_run_attempts.py --run-id pilot20_llama --task-list data/task_lists/pilot20.json \\
        --tasks-file outputs/tasks/pilot20.jsonl --profiles BF16,Q4_K_M \\
        --gguf BF16=/models/qwen3.5-4b-BF16.gguf --gguf Q4_K_M=/models/qwen3.5-4b-Q4_K_M.gguf \\
        --llama-server llama.cpp/build/bin/llama-server --tokenizer /models/Qwen3.5-4B \\
        --attempts 4 --slots 16 --energy nvml

Writes outputs/attempts/<run_id>.jsonl (issue #1 records) and outputs/attempts/<run_id>/<attempt_id>.npz.
Resumable: rerun the same command and attempts that already have a non-error record are skipped. An
infrastructure fault writes an end_reason "error" record and the attempt is rerun fresh, up to 3 times. SIGINT or
SIGTERM stops the run in about 10 s: no record is written after the signal, the server is stopped and the
episode containers are removed. After a SIGKILL, remove what is left with
    docker ps -q --filter name=qtrace-ep- --filter name=qtrace-grade- | xargs docker rm -f
Tasks come from scripts/p0_fetch_tasks.py; docs/06_harness.md lists the deviations from docs/04.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qtrace.agent import episode as ep_mod
from qtrace.agent.attempt import attempt_key, run_attempt
from qtrace.agent.energy_counter import BACKENDS, open_counter
from qtrace.agent.runtime_r2e import PROMPT_SOURCE, R2ERuntime, container_name, remove_live_containers
from qtrace.agent.server import LlamaServer, completion

LLAMA_COMMIT = "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"  # data/quant_tables/qwen3.5-4b_b1b770d9.json
PROFILES = ("BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q4_K_M_gate8")  # issue #1
MAX_INFRA_RETRIES = 3
# Set by SIGINT/SIGTERM. After it, workers start nothing and write nothing: a docker call cut short by the same
# Ctrl-C would otherwise be graded and recorded as a finished, unresolved attempt.
STOP = threading.Event()


def _on_signal(signum, frame):
    STOP.set()
    raise KeyboardInterrupt


def sha256_file(path, cache_file):
    """Full sha256 of a GGUF, cached by path, size and mtime (hashing 8 GB takes a while)."""
    st = path.stat()
    key = f"{path}:{st.st_size}:{int(st.st_mtime)}"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        cache[key] = h.hexdigest()
        cache_file.write_text(json.dumps(cache, indent=1))
    return cache[key]


def baseline_loader(task, cache_dir, lock):
    """A callable giving the untouched repo's test statuses, computed once per task in a fresh container."""
    def load():
        from qtrace.agent.r2e_grade import baseline_statuses

        path = cache_dir / (task["docker_image"].replace("/", "_").replace(":", "_") + ".json")
        with lock:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(baseline_statuses(task["docker_image"]), indent=0))
        return json.loads(path.read_text())
    return load


def completer(url, wall_cap_s):
    """/completion for one attempt; each request may take as long as the attempt has left, plus 30 min."""
    t0 = time.time()

    def complete(body):
        return completion(url, body, timeout=max(600.0, wall_cap_s - (time.time() - t0) + 1800))
    return complete


class JsonlLog:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, rec):
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def drop_partial_tail(path):
    """Move an unfinished last line (a write cut short by SIGKILL or power loss) to <path>.partial.

    Left in place, it would stop done_keys and every reader, and the next append would glue a whole record onto
    it. The attempt it belonged to has no finished record, so resuming reruns it.
    """
    if not path.exists():
        return
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        with open(f"{path}.partial", "ab") as f:
            f.write(data[keep:] + b"\n")
        with open(path, "r+b") as f:
            f.truncate(keep)


def done_keys(path):
    """(task_id, profile, attempt) of every attempt with a non-error record."""
    if not path.exists():
        return set()
    return {(r["task_id"], r["profile"], r["attempt"]) for r in map(json.loads, path.read_text().splitlines())
            if r["end_reason"] != "error"}


def say(msg):
    print(msg, flush=True)


def run_profile(profile, pending, args, tpl, counter, run, records):
    out = Path(args.out)
    server = LlamaServer(args.llama_server, args.gguf[profile], args.slots, ep_mod.CTX, args.port,
                         out / args.run_id / f"server_{profile}.log")
    run = {**run, "profile_file_sha256": sha256_file(Path(args.gguf[profile]), out / "gguf_sha256.json"),
           "profile_file": Path(args.gguf[profile]).name}
    grade_lock, queue, qlock = threading.Lock(), list(pending), threading.Lock()

    def worker(slot):
        while not STOP.is_set():
            with qlock:
                if not queue:
                    return
                task, index = queue.pop(0)
            tid = task["docker_image"]
            for tries in range(MAX_INFRA_RETRIES + 1):
                runtime = R2ERuntime(task, container_name(profile, tid, index), args.cpus, args.memory, grade_lock,
                                     baseline_loader(task, out / "baselines", grade_lock))
                try:
                    rec, retry = run_attempt(
                        task=task, profile=profile, index=index, try_index=tries, run=run, tpl=tpl,
                        complete=completer(server.url, args.wall_cap_h * 3600),
                        runtime=runtime, slot=slot, wall_cap_s=args.wall_cap_h * 3600, counter=counter,
                        log=lambda m, tid=tid, index=index: say(f"  [{profile} slot {slot}] {tid[12:40]} #{index} {m}"))
                except Exception as e:  # a bug outside the attempt (writing the episode): keep the others going
                    say(f"[{profile} slot {slot}] HARNESS ERROR {tid} #{index}: {e}\n{traceback.format_exc()}")
                    break
                if STOP.is_set() or server.stopping:  # the shutdown cut this attempt short: write nothing
                    return
                records.write(rec)
                say(f"[{profile} slot {slot}] {tid} #{index}: {rec['end_reason']} ({rec['budget']}) "
                    f"resolved={rec['resolved']} turns={rec['turns']} out={rec['tokens']['output']} "
                    f"ctx={rec['max_context']} wall={rec['wall_seconds']:.0f}s"
                    + (f" error: {rec['error'][:300]}" if rec["error"] else ""))
                if not retry:
                    break
                server.ensure_alive()

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(args.slots)]
    try:
        server.start()  # inside the try, so a Ctrl-C while the model loads still stops the server
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():  # a timed join, so a signal is handled within 50 ms whichever thread it hit
                t.join(0.05)
    finally:
        if any(t.is_alive() for t in threads):  # leaving early (signal or error): workers record nothing more
            STOP.set()
        server.stop()
        deadline = time.time() + 30  # let workers unwind and remove their own containers, then sweep
        for t in threads:
            t.join(max(0.0, deadline - time.time()))
        remove_live_containers()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, help="names outputs/attempts/<run_id>.jsonl")
    ap.add_argument("--task-list", required=True, help="a data/task_lists/*.json file; its name is the record's list")
    ap.add_argument("--tasks-file", required=True, help="R2E-Gym rows from scripts/p0_fetch_tasks.py")
    ap.add_argument("--profiles", default="BF16,Q4_K_M,Q3_K_M", help="run in this order, one server each")
    ap.add_argument("--gguf", action="append", default=[], metavar="PROFILE=PATH", help="one per profile")
    ap.add_argument("--llama-server", required=True, help=f"llama-server built at {LLAMA_COMMIT[:9]}")
    ap.add_argument("--llama-commit", default=LLAMA_COMMIT, help="the record's runtime_commit")
    ap.add_argument("--tokenizer", required=True, help="Qwen/Qwen3.5-4B folder with the chat template")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="the record's model (P2's manifest key)")
    ap.add_argument("--tensor-table", default="data/quant_tables/qwen3.5-4b_b1b770d9.json")
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--slots", type=int, default=16, help="llama-server slots and concurrent attempts")
    ap.add_argument("--out", default="outputs/attempts")
    ap.add_argument("--cpus", type=float, default=4.0)
    ap.add_argument("--memory", default="16g")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--wall-cap-h", type=float, default=8.0, help="infrastructure wall-clock cap per attempt")
    ap.add_argument("--energy", default="none", choices=["none", *BACKENDS])
    ap.add_argument("--idle-w", type=float, default=None, help="idle watts reference, written to energy.idle_w_ref")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):  # readers take run_id back from the file stem
        ap.error(f"--run-id {args.run_id!r}: use letters, digits, '_' and '-' only")
    args.gguf =dict(g.split("=", 1) for g in args.gguf)
    args.profiles = args.profiles.split(",")
    unknown = [p for p in args.profiles if p not in PROFILES]
    if unknown:
        ap.error(f"unknown profiles {unknown}; issue #1 names {PROFILES}")
    missing = [p for p in args.profiles if p not in args.gguf]
    if missing:
        ap.error(f"no --gguf for {missing}")
    return args


def main(argv=None):
    args = parse_args(argv)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    with open(args.task_list) as f:
        task_list = json.load(f)
    with open(args.tasks_file) as f:
        by_id = {r["docker_image"]: r for r in map(json.loads, f)}
    absent = [i for i in task_list["ids"] if i not in by_id]
    if absent:
        sys.exit(f"{len(absent)} tasks of {task_list['name']} are not in {args.tasks_file}, e.g. {absent[:2]}")
    rows = [by_id[i] for i in task_list["ids"]]
    out = Path(args.out)
    (out / args.run_id).mkdir(parents=True, exist_ok=True)
    tpl = ep_mod.Template(args.tokenizer)
    counter = open_counter(args.energy)
    run = {"run_id": args.run_id, "list": task_list["name"], "runtime": "llama.cpp", "runtime_commit": args.llama_commit,
           "model": args.model, "concurrency": args.slots, "grammar": False, "tensor_table_path": args.tensor_table,
           "tokenizer_revision": tpl.revision, "chat_template_sha256": tpl.chat_template_sha256,
           "budgets": {"ctx": ep_mod.CTX, "max_turns": ep_mod.MAX_TURNS,
                       "max_tokens_per_turn": ep_mod.MAX_TOKENS_PER_TURN, "tool_timeout_s": ep_mod.TOOL_TIMEOUT_S,
                       "wall_cap_s": args.wall_cap_h * 3600},
           "container": {"cpus": args.cpus, "memory": args.memory}, "prompt": PROMPT_SOURCE,
           "energy_backend": args.energy, "out_dir": str(out), "idle_w_ref": args.idle_w}
    path = out / f"{args.run_id}.jsonl"
    drop_partial_tail(path)
    records = JsonlLog(path)
    for profile in args.profiles:
        done = done_keys(path)
        pending = [(r, i) for i in range(args.attempts) for r in rows
                   if (r["docker_image"], profile, i) not in done]
        say(f"{profile}: {len(pending)} attempts pending")
        if pending:
            run_profile(profile, pending, args, tpl, counter, run, records)
            done = done_keys(path)
            missing = [attempt_key(args.run_id, profile, r["docker_image"], i) for r, i in pending
                       if (r["docker_image"], profile, i) not in done]
            if missing:  # retries exhausted or a harness error; rerunning the same command retries exactly these
                say(f"{profile}: {len(missing)} attempts have no finished record, e.g. {missing[:2]}; rerun to retry")
        if STOP.is_set():
            break


if __name__ == "__main__":
    main()
