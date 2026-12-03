"""R2E-Gym runtime with docs/04's interface: begin / context / tool / finalize / verify ("Runtimes").

One episode container per attempt (--network none, CPU, memory and pid caps, amd64), graded by R2E-Gym's own
tests in a fresh container through qtrace.agent.r2e_grade (PR #8), never in the agent's container.

Deviations from docs/04 and R2E-Gym that live here (the full list is docs/06_harness.md):
- Setup runs outside the model's context: R2E-Gym's setup_env venv links, without its `uv pip install chardet`
  (no network).
- Git history is reduced to HEAD's ancestry, as paper-2 does for SWE-bench: the images hold the upstream clone, so
  refs such as master point past HEAD to the fix commit. All refs are deleted, reflogs expired, and the object
  store repacked and pruned, so the fix commit, its trees and blobs are gone (3-5 s on pandas). R2E-Gym itself
  does no sanitizing. This runs before prepare_episode(): the prune would also delete its snapshot tree.
- The bash tool merges stdout and stderr (the grader's docker exec helper); paper-2 appended "[stderr]".
- Grading follows the issue #1 table: a submitted attempt is graded with grade_fresh (retried once; a second
  failure is an infrastructure fault). A budget or wall-clock ending is not tested: its Grading has zero counts,
  test_files_touched from the final diff, and grading_error "not_submitted". An agent that breaks git in /testbed
  so no diff can be read gets grading_error "final_diff failed: ..." and is unresolved.
"""

import hashlib
import re
import shlex
import subprocess
import threading
import time

from qtrace.agent.docker_exec import DockerContainer
from qtrace.agent.episode import MAX_TURNS, TOOL_TIMEOUT_S, InfraFault, ToolResult
from qtrace.agent.fingerprint import fingerprint
from qtrace.agent.r2e_grade import Grading, final_diff, grade_fresh, prepare_episode, touched_test_files

SETUP_TIMEOUT_S = 600
DOCKER_TIMEOUT_S = 120
PROMPT_SOURCE = ("mantra-energy paper-2 (stephen122204/mantra-energy@ea88f6f, swebench_workload.PROMPT + "
                 "agent_protocol.SYSTEM)")
# paper-2's swebench_workload.PROMPT, verbatim, then the turn budget.
PROMPT = ("You are working in the git repository at /testbed (the {repo} project at commit {base}). "
          "Resolve the issue below by editing non-test source files. Use the bash tool to inspect files, "
          "edit them and run commands or tests; it runs in /testbed and has no network access. "
          "Do not modify or add test files. When the change is complete, call submit_answer with "
          'arguments {{"answer": {{}}}}; the working-tree diff is your submission.\n\n<issue>\n{problem}\n</issue>')
SETUP = """set -e
git update-ref --no-deref HEAD "$(git rev-parse HEAD)"
ln -sfn /testbed/.venv /root/.venv
mkdir -p /root/.local/bin
ln -sf /testbed/.venv/bin/python /root/.local/bin/python
ln -sf /testbed/.venv/bin/python /root/.local/bin/python3
git for-each-ref --format='delete %(refname)' | git update-ref --no-deref --stdin
git reflog expire --expire=now --all
git repack -a -d -q
git prune --expire=now
git rev-parse HEAD
"""

LIVE = set()  # episode containers this process started and has not removed yet
_LIVE_LOCK = threading.Lock()
_DIGESTS = {}


def remove_live_containers():
    """Remove every episode container still listed (the runner calls this on shutdown)."""
    with _LIVE_LOCK:
        names = sorted(LIVE)
        LIVE.difference_update(names)
    if names:
        subprocess.run(["docker", "rm", "-f", *names], capture_output=True, check=False, timeout=DOCKER_TIMEOUT_S)


def issue_text(problem):
    """R2E-Gym's get_task_instruction: the [ISSUE] ... [/ISSUE] body when present."""
    m = re.search(r"\[ISSUE\](.*)\[/ISSUE\]", problem, re.DOTALL)
    return m.group(1) if m else problem


def image_digest(image):
    """The local image id (sha256 of its config), cached per process."""
    if image not in _DIGESTS:
        p = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True, text=True,
                           check=False, timeout=DOCKER_TIMEOUT_S)
        if p.returncode != 0:
            raise InfraFault(f"docker image inspect {image}: {p.stderr[-300:]}")
        _DIGESTS[image] = p.stdout.strip()
    return _DIGESTS[image]


def container_name(profile, task_id, index):
    return f"qtrace-ep-{profile.lower()}-{hashlib.sha1(task_id.encode()).hexdigest()[:8]}-{index}-{int(time.time())}"


class Container(DockerContainer):
    """Episode container with resource limits; docker-level failures raise InfraFault."""

    @classmethod
    def launch(cls, image, name, cpus, memory):
        with _LIVE_LOCK:
            LIVE.add(name)  # before docker run, so a run interrupted mid-launch is still cleaned up
        p = subprocess.run(["docker", "run", "-d", "--rm", "--platform", "linux/amd64", "--network", "none",
                            "--cpus", str(cpus), "--memory", memory, "--memory-swap", memory, "--pids-limit", "4096",
                            "--name", name, image, "sleep", "infinity"], capture_output=True, text=True, check=False,
                           timeout=DOCKER_TIMEOUT_S)
        if p.returncode != 0:
            with _LIVE_LOCK:
                LIVE.discard(name)
            raise InfraFault(f"docker run: {p.stderr[-300:]}")
        return cls(name)

    def stop(self):
        super().stop()
        with _LIVE_LOCK:
            LIVE.discard(self.name)

    def running(self):
        p = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name], capture_output=True,
                           text=True, check=False, timeout=DOCKER_TIMEOUT_S)
        return p.stdout.strip() == "true"

    def run(self, script, timeout):
        try:
            out, code = self.exec(script, timeout=timeout)
        except subprocess.TimeoutExpired:
            return b"", 124
        if code in (125, 126, 127, 137) and not self.running():
            raise InfraFault(f"container exited (code {code}): {out[-300:]!r}")
        return out, code


class R2ERuntime:
    """One attempt's container. baseline() returns the task's cached baseline test statuses (r2e_grade)."""

    def __init__(self, task, name, cpus, memory, grade_lock, baseline):
        self.task, self.name, self.cpus, self.memory = task, name, cpus, memory
        self.grade_lock, self.baseline = grade_lock, baseline
        self.c, self.base_tree, self.head = None, None, None
        self.image_digest = None
        self.setup_seconds = None

    def begin(self):
        t = time.time()
        self.image_digest = image_digest(self.task["docker_image"])
        self.c = Container.launch(self.task["docker_image"], self.name, self.cpus, self.memory)
        out, code = self.c.run(SETUP, timeout=SETUP_TIMEOUT_S)
        if code != 0:  # the repack can fail on memory or time under load: rerun fresh
            raise InfraFault(f"setup failed ({code}): {out[-300:]!r}")
        self.head = out.decode().strip().splitlines()[-1]
        try:
            self.base_tree = prepare_episode(self.c)  # hides the tests (docs/03's hide_tests())
        except RuntimeError as e:
            raise InfraFault(f"prepare_episode: {e}") from e
        self.setup_seconds = round(time.time() - t, 2)

    def context(self):
        user = PROMPT.format(repo=self.task["repo_name"], base=self.head[:12],
                             problem=issue_text(self.task["problem_statement"]))
        return user + f"\n\nYou have {MAX_TURNS} turns."

    def tool(self, command):
        t = time.time()
        out, code = self.c.run("exec bash -c " + shlex.quote(command), timeout=TOOL_TIMEOUT_S)
        seconds = time.time() - t
        try:
            fp = fingerprint(self.c)
        except RuntimeError as e:  # e.g. the agent removed .git; a crashed container is caught by the next call
            fp = f"error: {str(e)[:200]}"
        return ToolResult(out, code, seconds, fp)

    def cpu_seconds(self):
        """cgroup usage_usec of the container: the setup, repack and fingerprint execs included."""
        out, _ = self.c.run("cat /sys/fs/cgroup/cpu.stat", timeout=30)
        m = re.search(rb"usage_usec (\d+)", out)
        return round(int(m.group(1)) / 1e6, 2) if m else None

    def finalize(self):
        """(final diff, error): an error string when the agent broke git; a dead container is an InfraFault."""
        try:
            return final_diff(self.c, self.base_tree), None
        except RuntimeError as e:
            if not self.c.running():
                raise InfraFault(f"container gone before final_diff: {e}") from e
            return b"", f"final_diff failed: {e}"

    def verify(self, diff, diff_error, submitted):
        """Grading for the record: graded only when submitted (issue #1's table)."""
        if diff_error is not None:
            return Grading(False, 0, 0, 0, 0, grading_error=diff_error)
        if not submitted:
            return Grading(False, 0, 0, 0, 0, test_files_touched=bool(touched_test_files(diff)),
                           grading_error="not_submitted")
        # Before the lock: the runner's baseline loader takes the same (non-reentrant) lock to build its cache.
        baseline = self.baseline()
        with self.grade_lock:  # gradings run one at a time
            for tries in (0, 1):
                try:
                    return grade_fresh(self.task["docker_image"], diff, self.task["expected_output_json"], baseline)
                except Exception as e:
                    if tries:
                        raise InfraFault(f"grading failed twice: {type(e).__name__}: {e}") from e

    def stop(self):
        if self.c is not None:
            self.c.stop()
