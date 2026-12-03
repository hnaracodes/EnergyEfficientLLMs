"""Write the R2E-Gym-Subset rows of a task list to a JSONL file, for scripts/p0_run_attempts.py --tasks-file.

    python scripts/p0_fetch_tasks.py data/task_lists/pilot20.json outputs/tasks/pilot20.jsonl [IMAGE ...]

Rows are read at the dataset revision the list pins (sources.r2e_gym); extra images are appended. Needs
network access, pyarrow and huggingface_hub.
"""

import json
import sys

COLUMNS = ["docker_image", "repo_name", "commit_hash", "problem_statement", "expected_output_json"]


def main(argv=None):
    task_list, out, *extra = argv if argv is not None else sys.argv[1:]
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with open(task_list) as f:
        lst = json.load(f)
    wanted = list(dict.fromkeys(lst["ids"] + extra))
    fs = HfFileSystem()
    rows = {}
    for path in sorted(fs.glob(f"datasets/{lst['sources']['r2e_gym']}/data/*.parquet")):
        for r in pq.read_table(fs.open(path), columns=COLUMNS).to_pylist():
            if r["docker_image"] in wanted:
                rows[r["docker_image"]] = r
    missing = [w for w in wanted if w not in rows]
    if missing:
        sys.exit(f"not in the dataset: {missing}")
    with open(out, "w") as f:
        f.writelines(json.dumps(rows[w]) + "\n" for w in wanted)
    print(f"wrote {len(wanted)} rows to {out}")


if __name__ == "__main__":
    main()
