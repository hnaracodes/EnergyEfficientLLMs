"""Draw the M1 task list: pool200 minus pilot20, stratified by repo, seeded, written as m1_tasks.json.

Uses qtrace.tasklists (#3: the same largest-remainder allocation and per-repo seeded draw that made
pool200 and pilot20) and the lists in data/task_lists.

    python mac/m1/select_m1.py [N]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from qtrace.tasklists import HELDOUT_REPOS, POOL_REPOS, stratified_sample  # noqa: E402

SEED = 20261119
LISTS = ROOT / "data" / "task_lists"


def repo_of(image):
    return image.split("/")[1].split("_final:")[0]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 75
    pool = json.load(open(f"{LISTS}/pool200.json"))["ids"]
    pilot = set(json.load(open(f"{LISTS}/pilot20.json"))["ids"])
    heldout = set(json.load(open(f"{LISTS}/heldout691.json"))["ids"])
    eligible = [t for t in pool if t not in pilot]
    assert not set(eligible) & heldout and all(repo_of(t) in POOL_REPOS for t in eligible)
    assert not {repo_of(t) for t in eligible} & set(HELDOUT_REPOS)
    by_repo = {r: [t for t in eligible if repo_of(t) == r] for r in POOL_REPOS}
    ids = stratified_sample(by_repo, n, f"{SEED}:m1")
    counts = {r: sum(repo_of(t) == r for t in ids) for r in sorted(POOL_REPOS)}
    out = {"name": "m1", "seed": SEED, "size": len(ids),
           "size_note": f"Mac-scale M1: drawn from pool200 minus pilot20 ({len(eligible)} tasks), stratified by "
                        f"repo, seed string '{SEED}:m1'; sized to about 300 BF16 attempts at k=4",
           "by_repo": counts, "ids": ids,
           "sources": json.load(open(f"{LISTS}/pool200.json"))["sources"]}
    with open(Path(__file__).with_name("m1_tasks.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"m1: {len(ids)} tasks {counts}")


if __name__ == "__main__":
    main()
