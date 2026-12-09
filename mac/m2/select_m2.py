"""M2 arm selections with qtrace.p1_select.select (#14): random, fewest_turns, qtrace on the M1 pool.

    python mac/m2/select_m2.py [--attempts outputs/attempts/m1_pool.jsonl] [--work outputs/m2]

Mac-scale settings: min_candidates 2 (docs/04's P0b fallback; M1 has 4 attempts per task), score
kl_decision (docs/04's primary; no P0d score_choice.json exists here, so it is passed as score_override),
alpha 0.5, cost turns, seeds 0-2, no gates/did (kill rules unchecked), no joule estimates.
Reads WORK/scoring/scores.jsonl (score_q3.py) and writes WORK/selections.json:
{"summary": ..., "picks": {arm: {seed: [row per task]}}}.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo root, for qtrace

from qtrace.common import read_jsonl
from qtrace.p1_select import read_attempts, select


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempts", type=Path, default=Path("outputs/attempts/m1_pool.jsonl"))
    ap.add_argument("--work", type=Path, default=Path("outputs/m2"))
    args = ap.parse_args(argv)
    attempts = read_attempts(str(args.attempts))
    scores = read_jsonl(str(args.work / "scoring" / "scores.jsonl"))
    picks, summary = select(attempts, scores, None, None, None, pool_lists=("pool200",), min_candidates=2,
                            alpha=0.5, cost="turns", score_override="kl_decision", seeds=(0, 1, 2),
                            arms=("random", "fewest_turns", "qtrace"))
    out = {"summary": summary, "picks": {a: {str(s): rows for s, rows in by.items()} for a, by in picks.items()}}
    (args.work / "selections.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for arm, by in summary["arms"].items():
        print(arm, json.dumps(by["0"]))
    print("pool", summary["pool"]["n_tasks"], "tasks", summary["pool"]["n_candidates"], "candidates;",
          "flagged", summary["pool"]["flagged_excluded"], "dropped", summary["pool"]["dropped_tasks"])


if __name__ == "__main__":
    main()
