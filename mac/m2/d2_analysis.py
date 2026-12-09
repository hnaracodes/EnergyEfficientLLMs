"""D2 gate analysis for M2 (numpy only): writes WORK/d2_analysis.json and WORK/d2_analysis.md.

    python mac/m2/d2_analysis.py [--attempts outputs/attempts/m1_pool.jsonl] [--work outputs/m2]

Inputs: WORK/selections.json (select_m2.py; its candidate pool and picks), WORK/scoring/scores.jsonl
(score_q3.py) and the M1 attempt records (max_context). The score is the one select_m2.py ranked by
(summary.score.used, kl_decision on Q3_K_M).
"""

import argparse
import json
from pathlib import Path

import numpy as np

CAPS = (32768, 40960, 49152)


def ranks(x):
    """Average ranks (1-based), ties share their mean rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def pearson(a, b):
    a, b = np.asarray(a, float) - np.mean(a), np.asarray(b, float) - np.mean(b)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return None if d == 0 else float((a * b).sum() / d)


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def within(tasks, key):
    """Within-task rank association of score with key.

    pooled: Pearson over all runs of within-task-centered ranks (each task's ranks minus their mean).
    per_task: mean of per-task Spearman over tasks with n >= 3 (n = 2 gives only +-1).
    """
    ca, cb, per = [], [], []
    for runs in tasks.values():
        s, k = [r["score"] for r in runs], [r[key] for r in runs]
        rs, rk = ranks(s), ranks(k)
        ca += list(rs - rs.mean())
        cb += list(rk - rk.mean())
        if len(runs) >= 3:
            rho = spearman(s, k)
            if rho is not None:
                per.append(rho)
    return {"pooled_centered_ranks": pearson(ca, cb), "mean_per_task_n_ge_3": float(np.mean(per)) if per else None,
            "n_tasks_n_ge_3": len(per)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempts", type=Path, default=Path("outputs/attempts/m1_pool.jsonl"))
    ap.add_argument("--work", type=Path, default=Path("outputs/m2"))
    args = ap.parse_args(argv)
    work = args.work
    sel = json.loads((work / "selections.json").read_text())
    summary, picks = sel["summary"], sel["picks"]
    score_name = summary["score"]["used"]
    attempts = {}
    for line in args.attempts.read_text().splitlines():
        r = json.loads(line)
        attempts[r["attempt_id"]] = r
    # The candidate pool as select() saw it, rebuilt from the scores file joined to the attempts.
    scores = {}
    for line in (work / "scoring" / "scores.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["probe"] == "Q3_K_M":
            scores[r["attempt_id"]] = r
    pool_tasks = set(r["task_id"] for r in picks["fewest_turns"]["0"])
    tasks = {}
    for aid, s in scores.items():
        a = attempts[aid]
        if a["task_id"] not in pool_tasks or a["grading"]["test_files_touched"]:
            continue
        tasks.setdefault(a["task_id"], []).append({
            "attempt_id": aid, "score": s[score_name], "turns": a["turns"], "output_tokens": a["tokens"]["output"],
            "max_context": a["max_context"]})
    tasks = {t: sorted(v, key=lambda r: r["attempt_id"]) for t, v in sorted(tasks.items())}
    n_cands = sum(len(v) for v in tasks.values())
    assert n_cands == summary["pool"]["n_candidates"], (n_cands, summary["pool"]["n_candidates"])

    per_task = {}
    for t, runs in tasks.items():
        s = np.array([r["score"] for r in runs])
        per_task[t] = {"n": len(runs), "runs": runs, "mean": float(s.mean()), "min": float(s.min()),
                       "max": float(s.max()), "max_over_min": float(s.max() / s.min()),
                       "max_minus_min": float(s.max() - s.min())}
    means = np.array([v["mean"] for v in per_task.values()])
    ratio = np.array([v["max_over_min"] for v in per_task.values()])
    diff = np.array([v["max_minus_min"] for v in per_task.values()])
    all_s = np.array([r["score"] for runs in tasks.values() for r in runs])
    within_ss = sum(((np.array([r["score"] for r in runs]) - per_task[t]["mean"]) ** 2).sum()
                    for t, runs in tasks.items())
    total_ss = ((all_s - all_s.mean()) ** 2).sum()
    spread = {
        "within_task_max_over_min": {"median": float(np.median(ratio)), "mean": float(ratio.mean()),
                                     "min": float(ratio.min()), "max": float(ratio.max())},
        "within_task_max_minus_min": {"median": float(np.median(diff)), "mean": float(diff.mean()),
                                      "min": float(diff.min()), "max": float(diff.max())},
        "task_means": {"min": float(means.min()), "max": float(means.max()),
                       "max_over_min": float(means.max() / means.min()),
                       "max_minus_min": float(means.max() - means.min()), "sd": float(means.std(ddof=1))},
        "within_task_share_of_total_ss": float(within_ss / total_ss),
    }

    def pick_map(arm, seed):
        return {r["task_id"]: r["attempt_id"] for r in picks[arm][seed]}

    seeds = sorted(picks["qtrace"])
    fewest_tok = {t: min(runs, key=lambda r: (r["output_tokens"], r["attempt_id"]))["attempt_id"]
                  for t, runs in tasks.items()}
    min_score = {t: min(runs, key=lambda r: (r["score"], r["attempt_id"]))["attempt_id"] for t, runs in tasks.items()}
    n_t = len(tasks)
    agree = {}
    for s in seeds:
        q, ft = pick_map("qtrace", s), pick_map("fewest_turns", s)
        agree[s] = {"qtrace_eq_fewest_turns": sum(q[t] == ft[t] for t in tasks) / n_t,
                    "qtrace_eq_fewest_output_tokens": sum(q[t] == fewest_tok[t] for t in tasks) / n_t,
                    "min_score_eq_fewest_turns": sum(min_score[t] == ft[t] for t in tasks) / n_t,
                    "min_score_eq_fewest_output_tokens": sum(min_score[t] == fewest_tok[t] for t in tasks) / n_t,
                    "qtrace_eq_random": sum(q[t] == pick_map("random", s)[t] for t in tasks) / n_t}
    expected_random = float(np.mean([1 / len(runs) for runs in tasks.values()]))

    runs = [r for v in tasks.values() for r in v]
    corr = {"pooled": {"score_vs_output_tokens": spearman([r["score"] for r in runs], [r["output_tokens"] for r in runs]),
                       "score_vs_turns": spearman([r["score"] for r in runs], [r["turns"] for r in runs])},
            "within_task": {"score_vs_output_tokens": within(tasks, "output_tokens"),
                            "score_vs_turns": within(tasks, "turns")}}

    ctx = {}
    for s in seeds:
        q = pick_map("qtrace", s)
        mc = [attempts[q[t]]["max_context"] for t in tasks]
        ctx[s] = {f"<={c}": sum(m <= c for m in mc) for c in CAPS} | {"n": len(mc), "max": max(mc)}
    ctx_all = {f"<={c}": sum(r["max_context"] <= c for r in runs) for c in CAPS} | {"n": len(runs)}

    out = {"score": score_name, "probe": summary["config"]["probe"], "alpha": summary["config"]["alpha"],
           "n_tasks": n_t, "n_runs": len(runs), "dropped_tasks": summary["pool"]["dropped_tasks"],
           "flagged_excluded": summary["pool"]["flagged_excluded"], "spread": spread,
           "agreement_by_seed": agree, "expected_random_agreement": expected_random,
           "spearman": corr, "qtrace_pick_max_context_by_seed": ctx, "all_candidates_max_context": ctx_all,
           "per_task": per_task}
    (work / "d2_analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    (work / "d2_analysis.md").write_text(markdown(out))
    print((work / "d2_analysis.md").read_text())


def f(x, spec=".3f"):
    return "-" if x is None else format(x, spec)


def markdown(o):
    sp, s0 = o["spread"], o["agreement_by_seed"]
    seeds = sorted(s0)
    lines = [
        "# M2 D2 gate analysis (Mac scale)", "",
        f"Score: {o['score']} on the {o['probe']} probe against BF16 (kl_score helper, llama.cpp b1b770d9, "
        f"n_batch 512). qtrace arm: alpha {o['alpha']} on turn rank and score rank. Pool: {o['n_tasks']} tasks, "
        f"{o['n_runs']} resolved BF16 runs from M1. Dropped tasks (fewer than 2 candidates): "
        f"{json.dumps(o['dropped_tasks']) if o['dropped_tasks'] else 'none'}; runs excluded by the test-file "
        f"tripwire: {json.dumps(o['flagged_excluded'])}.", "",
        "## Score spread", "",
        f"- Within-task max/min: median {f(sp['within_task_max_over_min']['median'])}, mean "
        f"{f(sp['within_task_max_over_min']['mean'])}, range {f(sp['within_task_max_over_min']['min'])}-"
        f"{f(sp['within_task_max_over_min']['max'])}.",
        f"- Within-task max-min: median {f(sp['within_task_max_minus_min']['median'], '.4f')}, mean "
        f"{f(sp['within_task_max_minus_min']['mean'], '.4f')}, range {f(sp['within_task_max_minus_min']['min'], '.4f')}-"
        f"{f(sp['within_task_max_minus_min']['max'], '.4f')}.",
        f"- Task means: {f(sp['task_means']['min'], '.4f')} to {f(sp['task_means']['max'], '.4f')} (max/min "
        f"{f(sp['task_means']['max_over_min'])}, max-min {f(sp['task_means']['max_minus_min'], '.4f')}, SD "
        f"{f(sp['task_means']['sd'], '.4f')}).",
        f"- Share of the total sum of squares that is within tasks: {f(sp['within_task_share_of_total_ss'])}.", "",
        "## Pick agreement (share of tasks)", "",
        "| seed | qtrace = fewest_turns | qtrace = fewest output tokens | min score = fewest_turns | "
        "min score = fewest output tokens | qtrace = random |", "|---|---|---|---|---|---|",
        *[f"| {s} | {f(s0[s]['qtrace_eq_fewest_turns'])} | {f(s0[s]['qtrace_eq_fewest_output_tokens'])} | "
          f"{f(s0[s]['min_score_eq_fewest_turns'])} | {f(s0[s]['min_score_eq_fewest_output_tokens'])} | "
          f"{f(s0[s]['qtrace_eq_random'])} |" for s in seeds], "",
        f"Expected agreement of a random pick with any fixed pick (mean of 1/n): {f(o['expected_random_agreement'])}. "
        "\"min score\" is the pure lowest-score pick (the stable arm's rule), shown because qtrace mixes the turn rank "
        "into its pick.", "",
        "## Spearman rank correlation of the score", "",
        "| | output tokens | turns |", "|---|---|---|",
        f"| pooled (all runs) | {f(o['spearman']['pooled']['score_vs_output_tokens'])} | "
        f"{f(o['spearman']['pooled']['score_vs_turns'])} |",
        f"| within task, centered ranks pooled | "
        f"{f(o['spearman']['within_task']['score_vs_output_tokens']['pooled_centered_ranks'])} | "
        f"{f(o['spearman']['within_task']['score_vs_turns']['pooled_centered_ranks'])} |",
        f"| within task, mean per-task rho (tasks with n >= 3: "
        f"{o['spearman']['within_task']['score_vs_turns']['n_tasks_n_ge_3']}) | "
        f"{f(o['spearman']['within_task']['score_vs_output_tokens']['mean_per_task_n_ge_3'])} | "
        f"{f(o['spearman']['within_task']['score_vs_turns']['mean_per_task_n_ge_3'])} |", "",
        "## max_context of the qtrace picks (training cap)", "",
        "| seed | n | <= 32768 | <= 40960 | <= 49152 | max |", "|---|---|---|---|---|---|",
        *[f"| {s} | {c['n']} | {c['<=32768']} | {c['<=40960']} | {c['<=49152']} | {c['max']} |"
          for s, c in o["qtrace_pick_max_context_by_seed"].items()],
        f"| all candidates | {o['all_candidates_max_context']['n']} | {o['all_candidates_max_context']['<=32768']} | "
        f"{o['all_candidates_max_context']['<=40960']} | {o['all_candidates_max_context']['<=49152']} | |", "",
        "## Per task", "",
        "| task | n | score per run | turns | output tokens | max_context |", "|---|---|---|---|---|---|",
    ]
    for t, v in o["per_task"].items():
        rs = v["runs"]
        lines.append(f"| {t.split('/')[-1][:40]} | {v['n']} | {', '.join(f(r['score'], '.4f') for r in rs)} | "
                     f"{', '.join(str(r['turns']) for r in rs)} | {', '.join(str(r['output_tokens']) for r in rs)} | "
                     f"{', '.join(str(r['max_context']) for r in rs)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
