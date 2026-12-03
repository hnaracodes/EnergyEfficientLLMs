"""Load harness output with every record reader of the analysis PRs; run by tests/test_r2e_harness.py.

    PYTHONPATH=<tree with PRs #6, #7, #12-#15, #17 merged> python tests/consumer_readers.py ATTEMPTS_DIR

ATTEMPTS_DIR holds p0b_fake.jsonl (pool200, BF16 and Q4_K_M, concurrency 1) and p1_fake.jsonl (inrepo_test), as
the test writes them. Prints one JSON object with what each reader returned. The readers come from PYTHONPATH,
so this file imports nothing from the harness branch.
"""

import importlib.util
import json
import os
import sys


def script(root, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(folder):
    import qtrace
    from qtrace import energy_model, exit_report, p0_analysis, p0d, p1_select, p2_data, sft
    from qtrace.common import read_jsonl

    root = os.path.dirname(os.path.dirname(os.path.abspath(qtrace.__file__)))
    pool_path, p1_path = os.path.join(folder, "p0b_fake.jsonl"), os.path.join(folder, "p1_fake.jsonl")
    rows = read_jsonl(pool_path)
    out = {"reader_tree": root}

    kept, dropped = p0_analysis.clean(rows)  # 6
    out["p0_analysis"] = {"kept": len(kept), "dropped": dropped,
                          "primary": p0_analysis.p0a_primary(kept, n_boot=50)["R"],
                          "factors": p0_analysis.p0a_factors(kept)["length_factor"],
                          "flagged_share": p0_analysis.flagged_share(kept)}

    stats = exit_report.attempt_stats(rows)  # 7
    s = stats["llama.cpp"]
    out["exit_report"] = {"n_attempts": s["n_attempts"], "n_error": s["n_error"], "sampler_ok": s["sampler_check"]["ok"],
                          "end_reason_share": s["end_reason_share"], "pilot_rates": s["pilot_rates"]}

    resolved_bf16 = [r for r in kept if r["profile"] == "BF16" and r["resolved"]]
    scores = [{"attempt_id": r["attempt_id"], "probe": probe, "task_id": r["task_id"], "kl_decision": 0.1 * i,
               "kl_command": 0.2, "kl_mean": 0.05 * i, "entropy_mean": 0.3, "entropy_decision": 0.4}
              for i, r in enumerate(resolved_bf16) for probe in ("Q3_K_M", "Q4_K_M")]
    runs, info = p0d.join_runs(rows, scores, run_ids={"p0b_fake"})  # 12
    pool_score = script(root, "p0d_score_pool")
    pruns, _, n_error = pool_score.pool_runs([pool_path], ("pool200",), {"p0b_fake"})
    episodes = [pool_score.load_episode(p) for _, p in pruns]
    out["p0d"] = {"runs": len(runs), "n_eligible_without_q3": info["n_eligible_without_q3"],
                  "infra_error_excluded": info["infra_error_excluded"], "pool_runs": len(pruns), "n_error": n_error,
                  "episodes": [{"tokens": int(e["input_ids"].shape[1]), "calls": len(e["tool_call_positions"]),
                                "commands": len(e["command_spans"]), "turns": len(e["turn_spans"])} for e in episodes]}

    pool, n_err, _ = energy_model.pool_records(rows)  # 13
    fit, excluded = energy_model.fit_attempts(rows)
    coef = {"coef": {"intercept": 1.0, "output": 0.01, "uncached": 0.001}}
    agree = energy_model.pick_agreement(pool, lambda r: energy_model.estimate_attempt_joules(r, coef, idle_w=20.0),
                                        lambda r: r["turns"], min_candidates=2)
    out["energy_model"] = {"pool": len(pool), "n_error": n_err, "fit_profiles": {p: len(a) for p, a in fit.items()},
                           "excluded": excluded, "measured_turns": sum(len(a["raw"]) for a in fit["BF16"]),
                           "pick_agreement_tasks": agree["n_tasks"]}

    attempts = p1_select.read_attempts(pool_path)  # 14
    q3 = {s["attempt_id"]: s for s in scores if s["probe"] == "Q3_K_M"}
    joules = {r["attempt_id"]: energy_model.estimate_attempt_joules(r, coef, idle_w=20.0) for r in pool}
    by_task, report = p1_select.candidates(attempts, ["pool200"], 2, q3, joules, "kl_decision")
    out["p1_select"] = {"tasks": {t: len(c) for t, c in sorted(by_task.items())},
                        "infra_error_excluded": report["infra_error_excluded"]}

    loaded = [sft.load_episode(r["episode_path"]) for r in attempts if r["end_reason"] != "error"]  # 15
    out["sft"] = {"episodes": len(loaded), "model_tokens": [int(e["model_mask"].sum()) for e in loaded]}

    energy = {"ranking": {"quantity": p2_data.WHOLE_ATTEMPT, "provisional": True},
              "profiles": {p: {"raw": coef, "idle_w": 20.0} for p in ("BF16", "Q4_K_M")}}
    data = p2_data.load(read_jsonl(p1_path), {"Qwen/Qwen3.5-4B": {"arm": "random", "seed": 1}}, energy, "p1")  # 17
    out["p2_data"] = {"cells": sorted(f"{a}/{rep}/{p}" for a, rep, p in data["cells"]), "n_rows": data["n_rows"],
                      "n_reruns_used": data["n_reruns_used"]}
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
