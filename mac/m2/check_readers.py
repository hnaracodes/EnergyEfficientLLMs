"""Load converted M1 records (copy of mac/m0/check_readers.py) with the analysis PRs' readers; prints one JSON
object.

    python mac/m2/check_readers.py outputs/attempts/m1_pool.jsonl

Run from the repo root on a tree with #6, #7, #13, #14 and #15 merged.

Nothing from the harness is imported, so the readers see the files exactly as written.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo root, for qtrace

from qtrace import energy_model, exit_report, p0_analysis, p1_select, sft
from qtrace.common import read_jsonl


def main(path):
    rows = read_jsonl(path)
    kept, dropped = p0_analysis.clean(rows)  # 6
    out = {"p0_analysis": {"kept": len(kept), "dropped": dropped}}
    if {"BF16", "Q4_K_M"} <= {r["profile"] for r in kept}:
        out["p0_analysis"]["primary_R"] = p0_analysis.p0a_primary(kept, n_boot=50)["R"]
    s = exit_report.attempt_stats(rows)["llama.cpp"]  # 7
    out["exit_report"] = {k: s[k] for k in ("n_attempts", "n_error", "end_reason_share", "pilot_rates")}
    out["exit_report"]["sampler_ok"] = s["sampler_check"]["ok"]
    pool, n_err, skipped = energy_model.pool_records(rows, lists=("pool200",))  # 13: M1 records carry list pool200
    out["energy_model"] = {"pool": len(pool), "n_error": n_err, "skipped": skipped}
    attempts = p1_select.read_attempts(path)  # 14
    eps = [sft.load_episode(r["episode_path"]) for r in attempts if r["end_reason"] != "error"]  # 15
    out["p1_select"] = {"rows": len(attempts), "episodes_loaded": len(eps),
                        "model_tokens": [int(e["model_mask"].sum()) for e in eps]}
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
