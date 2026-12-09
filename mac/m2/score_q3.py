"""Score M1 pool runs against the Q3_K_M probe only, with #12's p0d_score_pool.score_pool.

    python mac/m2/score_q3.py outputs/attempts/m1_pool.jsonl --kl-score <kl_score helper> --gguf-dir <dir>

The script's CLI requires --gguf-q4 and would score Q4_K_M after Q3_K_M; this calls score_pool with one
probe instead (D1: Q3_K_M is the Mac run's primary). The pool is the resolved runs of tasks with at least
--min-successes resolved runs (112 runs on 37 tasks for M1), written to WORK/pool.jsonl with absolute episode
paths; score_pool then drops the runs the test-file tripwire flags. Resumes from WORK/scores.jsonl.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from p0d_score_pool import score_pool  # noqa: E402


def write_pool(attempts, out, min_successes):
    """Resolved runs of tasks with >= min_successes of them, episode_path made absolute; returns their count."""
    rows = [json.loads(line) for line in Path(attempts).read_text().splitlines() if line.strip()]
    wins = Counter(r["task_id"] for r in rows if r["resolved"])
    base = os.path.dirname(os.path.abspath(attempts))
    keep = [{**r, "episode_path": os.path.join(base, r["episode_path"])} for r in rows
            if r["resolved"] and wins[r["task_id"]] >= min_successes]
    out.write_text("".join(json.dumps(r) + "\n" for r in keep))
    return len(keep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("attempts", help="converted M1 records (convert_m1.py)")
    ap.add_argument("--kl-score", required=True, help="the kl_score helper binary (#11, qtrace/kl_score.cpp)")
    ap.add_argument("--gguf-dir", type=Path, required=True, help="holds qwen3.5-4b-nomtp-{BF16,Q3_K_M}.gguf")
    ap.add_argument("--work", type=Path, default=Path("outputs/m2/scoring"))
    ap.add_argument("--run-id", default="m1_pool")
    ap.add_argument("--min-successes", type=int, default=2)
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    pool = args.work / "pool.jsonl"
    print(f"{write_pool(args.attempts, pool, args.min_successes)} runs in {pool}")
    g = args.gguf_dir
    report = score_pool([str(pool)], args.kl_score, str(g / "qwen3.5-4b-nomtp-BF16.gguf"),
                        {"Q3_K_M": str(g / "qwen3.5-4b-nomtp-Q3_K_M.gguf")}, ["pool200"],
                        str(args.work / "scores.jsonl"), batch=8, run_ids={args.run_id},
                        positions_dir=str(args.work / "positions"), llama_commit="b1b770d90", machine="mac-48gb")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
