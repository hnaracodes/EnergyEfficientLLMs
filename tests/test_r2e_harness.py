"""The R2E-Gym harness without a server or Docker: parser, repair path, token store, budgets, records, readers.

Real completions are model-written spans of Qwen3.5-4B smoke episodes (tests/data/qwen35_completions.json: token
ids as sampled, their decoded text, and the commands the runner executed). Tests that render or tokenize need
QTRACE_QWEN35_4B (a Qwen/Qwen3.5-4B folder, CPU only). The consumer check also needs QTRACE_INTEGRATION_TREE,
a checkout with the analysis PRs (#6, #7, #12-#15, #17) merged; it loads this harness's output with their readers
in a subprocess.
"""

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from qtrace.agent import episode as ep
from qtrace.agent.attempt import attempt_seed, run_attempt
from qtrace.agent.episode import Episode, InfraFault, ToolResult, parse, run_episode, tool_body, truncate_middle
from qtrace.agent.r2e_grade import Grading
from qtrace.agent.runtime_r2e import issue_text

HERE = Path(__file__).resolve().parent
COMPLETIONS = json.loads((HERE / "data" / "qwen35_completions.json").read_text())
MODEL = os.environ.get("QTRACE_QWEN35_4B")
INTEGRATION = os.environ.get("QTRACE_INTEGRATION_TREE")
needs_tok = pytest.mark.skipif(not MODEL, reason="needs QTRACE_QWEN35_4B (a Qwen/Qwen3.5-4B folder)")
CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
SUBMIT = "<tool_call>\n<function=submit_answer>\n<parameter=answer>\n{}\n</parameter>\n</function>\n</tool_call>"
TASK = {"docker_image": "namanjain12/pandas_final:aaaa", "repo_name": "pandas"}


def call(name, param, value):
    return f"<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>"


def bash(cmd):
    return "</think>\n\n" + call("bash", "command", cmd)


# -- parser ---------------------------------------------------------------------------------------------------


def test_real_completions_parse_to_the_recorded_calls():
    assert len(COMPLETIONS) >= 15
    for c in COMPLETIONS:
        p = parse(c["text"])
        assert p.category is None, (c["source"], c["turn"], p.detail)
        if c["submit"]:
            assert [x.name for x in p.calls] == ["submit_answer"]
        else:
            assert [x.args["command"] for x in p.calls] == c["commands"]
            for x in p.calls:  # offsets point into the completion text
                s, e = x.value_spans["command"]
                assert c["text"][s:e] == x.args["command"] and c["text"].startswith("<tool_call>", x.start)


def test_real_completion_mutations_get_the_agreed_categories():
    text = next(c["text"] for c in COMPLETIONS if c["commands"])
    head, body = text.split("<tool_call>", 1)
    cmd = parse(text).calls[0].args["command"]
    dup = head + "<tool_call>" + body.replace("</parameter>", "</parameter>\n<parameter=command>\nls\n</parameter>", 1)
    cases = {
        text + "\nThat should show the files.": "text_after_call",
        head + "<tool_call>" + body.split("</parameter>")[0]: "misnested_tag",  # cut mid-call
        text.replace("</think>", ""): "misnested_tag",  # a call inside an unclosed think block
        text.replace("<function=bash>", "<function=shell>"): "wrong_name",
        dup: "wrong_name",  # a repeated parameter must not silently overwrite the first
        text + "\n" + call("submit_answer", "answer", "{}"): "wrong_name",
        head: "no_call_no_answer",
    }
    for bad, category in cases.items():
        assert parse(bad).category == category, bad[-200:]
        assert category in ep.MALFORMED
    two = parse(text + "\n" + call("bash", "command", "git diff"))
    assert two.category is None and [x.args["command"] for x in two.calls] == [cmd, "git diff"]


@pytest.mark.parametrize("text, category", [
    ("I am still thinking", "no_call_no_answer"),
    ("</think>\n\nThe fix is done.", "no_call_no_answer"),
    ("still thinking " + CALL, "misnested_tag"),
    ("</think>\n\n" + CALL.replace("</tool_call>", ""), "misnested_tag"),
    ("</think>\n\n" + CALL.replace("</parameter>\n", ""), "misnested_tag"),
    ("</think>\n\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>", "misnested_tag"),
    ("</think>\n\n" + CALL.replace("function=bash", "function=shell"), "wrong_name"),
    ("</think>\n\n" + CALL.replace("parameter=command", "parameter=cmd"), "wrong_name"),
    ("</think>\n\n" + call("bash", "command", "  "), "wrong_name"),
    ("</think>\n\n" + CALL + "\nDone, that should list files.", "text_after_call"),
    ("</think>\n\n" + CALL + "\n" + SUBMIT, "wrong_name"),
])
def test_malformed(text, category):
    assert parse(text).category == category


def test_well_formed_calls():
    assert [(c.name, c.args) for c in parse("plan\n</think>\n\n" + CALL).calls] == [("bash", {"command": "ls -la"})]
    two = parse("</think>\n\nI will look.\n\n" + CALL + "\n" + CALL.replace("ls -la", "cat a\nb"))
    assert [c.args["command"] for c in two.calls] == ["ls -la", "cat a\nb"]
    assert [(c.name, c.args) for c in parse("</think>\n\n" + SUBMIT).calls] == [("submit_answer", {"answer": "{}"})]


def test_paper2_helpers():
    out, cut = truncate_middle("a" * 6000 + "b" * 6000)
    assert cut and out.startswith("a" * 5000) and out.endswith("b" * 5000) and "2000 characters omitted" in out
    assert truncate_middle("short") == ("short", False)
    assert issue_text("x [ISSUE]\nbody\n[/ISSUE] y") == "\nbody\n" and issue_text("plain") == "plain"
    body = json.loads(tool_body("ok", {"exit_code": 0, "output": "hi"}, 7))
    assert body == {"result": {"exit_code": 0, "output": "hi"}, "status": "ok", "turns_remaining": 7}
    assert attempt_seed("t", 0) == attempt_seed("t", 0) != attempt_seed("t", 1)
    assert set(ep.SAMPLER) == {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"}
    assert ep.LLAMA_SAMPLER["repeat_penalty"] == 1.0 and "repetition_penalty" not in ep.LLAMA_SAMPLER


# -- fakes ----------------------------------------------------------------------------------------------------


class FakeRuntime:
    image_digest = "sha256:" + "0" * 64
    setup_seconds = 0.5

    def __init__(self, resolved=True, delay=0.0, begin_fault=False):
        self.resolved, self.delay, self.begin_fault, self.stopped = resolved, delay, begin_fault, False

    def begin(self):
        if self.begin_fault:
            raise InfraFault("docker run: no space left on device")

    def context(self):
        return "Fix the issue in /testbed."

    def tool(self, command):
        time.sleep(self.delay)
        if "sleep" in command:
            return ToolResult(b"", 124, self.delay, "fp")
        return ToolResult(f"ran {command}\n".encode(), 0, 0.01, "fp")

    def cpu_seconds(self):
        return 1.5

    def finalize(self):
        return b"diff --git a/pandas/x.py b/pandas/x.py\n", None

    def verify(self, diff, diff_error, submitted):
        if not submitted:
            return Grading(False, 0, 0, 0, 0, grading_error="not_submitted")
        return Grading(self.resolved, int(self.resolved), 1, 3, 3)

    def stop(self):
        self.stopped = True


class FakeCounter:
    def __init__(self):
        self.j = 100.0

    def read_joules(self):
        self.j += 2.5
        return self.j


def scripted(tpl, replies, prompts):
    """A /completion stand-in serving `replies` in order: text (EOS added), token ids, or ("limit", text)."""
    it = iter(replies)

    def complete(body):
        prev = prompts[-1] if prompts else []
        prompts.append(list(body["prompt"]))
        r = next(it)
        stop = "eos"
        if isinstance(r, tuple):
            stop, toks = "limit", tpl.encode(r[1])
        else:
            toks = tpl.encode(r) + [tpl.im_end] if isinstance(r, str) else list(r)
        time.sleep(0.02)  # 10 ms "prefill" then 10 ms "decode", by the timings below
        return {"tokens": toks, "stop_type": stop,
                "generation_settings": {k: v for k, v in body.items() if k != "prompt"},
                "timings": {"predicted_n": len(toks), "prompt_n": len(body["prompt"]) - len(prev),
                            "cache_n": len(prev), "prompt_ms": 10.0, "predicted_ms": 10.0}}
    return complete


@pytest.fixture(scope="module")
def tpl():
    if not MODEL:
        pytest.skip("needs QTRACE_QWEN35_4B")
    return ep.Template(MODEL)


def episode(tpl, replies, runtime=None, wall_cap_s=3600.0, counter=None):
    prompts = []
    e = Episode(seq=tpl.encode(tpl.initial("fix it")))
    first = list(e.seq)
    run_episode(e, tpl, scripted(tpl, replies, prompts), runtime or FakeRuntime(), slot=0, seed=7, t0=time.time(),
                wall_cap_s=wall_cap_s, counter=counter, attributable=counter is not None)
    return first, prompts, e


def real(kind):
    return [c for c in COMPLETIONS if (c["submit"] if kind == "submit" else c["commands"])]


# -- token store ----------------------------------------------------------------------------------------------


@needs_tok
def test_token_sequence_matches_template_rendering(tpl):
    """Prompt + generated tokens + suffix equals the template's own rendering of the same conversation."""
    first = tpl.initial("fix it")
    assert first.endswith("<|im_start|>assistant\n<think>\n") and "<function=example_function_name>" in first
    gen = "plan\n</think>\n\n" + CALL + "<|im_end|>"
    contents = ['{"status": "ok"}', '{"status": "ok", "x": 1}']
    seq = tpl.encode(first) + tpl.encode(gen) + tpl.encode(tpl.tool_suffix(contents))
    msgs = [{"role": "system", "content": ep.SYSTEM}, {"role": "user", "content": "fix it"},
            {"role": "assistant", "content": "", "reasoning_content": "plan",
             "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": "ls -la"}}}]},
            *({"role": "tool", "content": c} for c in contents)]
    expected = tpl.render(msgs, tools=ep.TOOLS, add_generation_prompt=True)
    assert tpl.decode(seq) == expected
    assert tpl.encode(expected) == seq


@needs_tok
def test_real_tokens_give_call_positions_and_command_spans(tpl):
    replies = [c["ids"] for c in real("bash")] + [real("submit")[0]["ids"]]
    _, _, e = episode(tpl, replies)
    assert e.end_reason == "submitted" and e.span_map_failures == 0
    commands = [cmd for c in real("bash") for cmd in c["commands"]]
    assert len(e.command_spans) == len(commands) and len(e.tool_call_positions) == len(commands) + 1
    tool_call = tpl.tok.convert_tokens_to_ids("<tool_call>")
    a = e.arrays()
    assert all(a["input_ids"][p] == tool_call and a["model_mask"][p] for p in e.tool_call_positions)
    for (s, t), cmd in zip(e.command_spans, commands, strict=True):
        text = tpl.decode(e.seq[s:t])
        assert cmd.strip() in text and len(text) - len(cmd) <= 3 and a["model_mask"][s:t].all()
    # model_mask is true exactly on the sampled tokens
    assert a["model_mask"].sum() == sum(len(r) for r in replies)
    for (s, t), r in zip(e.turn_spans, replies, strict=True):
        assert e.seq[s:t] == r


@needs_tok
def test_repair_goes_inside_tool_response_and_episode_only_appends(tpl):
    replies = ["plan\n</think>\n\n" + call("bash", "command", "ls") + "\nDone.",  # text after the call
               bash("timeout 5 sleep 10"),  # the model's own exit 124, not the budget
               "</think>\n\n" + SUBMIT]
    first, prompts, e = episode(tpl, replies)
    seq, spans = e.seq, e.turn_spans
    assert (e.end_reason, len(e.per_turn), e.repairs, e.tool_calls) == ("submitted", 3, 1, 1)
    assert e.malformed["text_after_call"] == 1 and e.per_turn[0]["malformed"] == "text_after_call"
    assert e.per_turn[1]["tools"][0]["exit_code"] == 124 and e.malformed_raw[0]["text"].endswith("Done.")
    repair = tpl.decode(seq[spans[0][1]:spans[1][0]])
    assert repair.startswith("\n<|im_start|>user\n<tool_response>\n{") and '"status": "error"' in repair
    assert repair.endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")
    assert tpl.decode(seq).count("<|im_start|>user\n") == 3  # the task, then two tool turns; no user repair
    assert e.tool_response_spans == [[spans[0][1], spans[1][0]], [spans[1][1], spans[2][0]]]
    for earlier, later in itertools.pairwise(prompts):  # nothing is re-rendered
        assert later[:len(earlier)] == earlier
    assert seq[:len(prompts[-1])] == prompts[-1] and spans[-1][1] == len(seq)
    assert e.tokens["input_uncached"] == len(first) + sum(t - s for s, t in e.tool_response_spans)
    assert e.tokens["input_cached"] == sum(len(p) for p in prompts) - e.tokens["input_uncached"]
    assert e.tokens["output"] == sum(t - s for s, t in spans)
    assert e.server_sampler["repeat_penalty"] == 1.0 and e.server_sampler["seed"] == ep.turn_seed(7, 0)


@needs_tok
def test_budgets(tpl, monkeypatch):
    monkeypatch.setattr(ep, "MAX_TURNS", 2)
    first, prompts, e = episode(tpl, [bash("ls"), bash("ls")])
    assert (e.end_reason, e.budget) == ("turn_limit", "turns")
    # the last tool response was appended but never sent, so it is not charged as input
    assert e.tokens["input_uncached"] == len(first) + len(prompts[1]) - e.turn_spans[0][1]
    monkeypatch.setattr(ep, "MAX_TURNS", 100)

    _, _, e = episode(tpl, [("limit", "thinking " * 50)])
    assert (e.end_reason, e.budget) == ("turn_limit", "max_tokens_per_turn")
    assert e.malformed["truncated_call"] == 1 and e.repairs == 0

    monkeypatch.setattr(ep, "CTX", len(tpl.encode(tpl.initial("fix it"))) + 40)
    _, _, e = episode(tpl, [("limit", "thinking " * 50)])
    assert (e.end_reason, e.budget, e.malformed["truncated_call"]) == ("context_limit", "context", 0)
    monkeypatch.setattr(ep, "CTX", 65536)

    monkeypatch.setattr(ep, "TOOL_TIMEOUT_S", 0.01)
    _, _, e = episode(tpl, [bash("sleep 999")], runtime=FakeRuntime(delay=0.02))
    assert (e.end_reason, e.budget) == ("turn_limit", "tool_timeout")

    _, _, e = episode(tpl, [], wall_cap_s=-1.0)
    assert (e.end_reason, e.budget, e.per_turn) == ("infra_timeout", "wall_clock", [])


# -- attempt records ------------------------------------------------------------------------------------------


def attempt(tpl, out, replies, *, run_id="r1", list_="pool200", profile="BF16", index=0, concurrency=1,
            runtime=None, counter=None, task=TASK):
    run = {"run_id": run_id, "list": list_, "runtime": "llama.cpp",
           "runtime_commit": "b1b770d90d94cad9e9ea5b993bdbc383a522fb28", "model": "Qwen/Qwen3.5-4B",
           "concurrency": concurrency, "grammar": False, "tensor_table_path": "data/quant_tables/qwen3.5-4b_b1b770d9.json",
           "tokenizer_revision": tpl.revision, "chat_template_sha256": tpl.chat_template_sha256,
           "profile_file_sha256": "ab" * 32, "out_dir": str(out), "idle_w_ref": 20.0}
    rec, retry = run_attempt(task=task, profile=profile, index=index, try_index=0, run=run, tpl=tpl,
                             complete=scripted(tpl, replies, []), runtime=runtime or FakeRuntime(), slot=0,
                             wall_cap_s=3600.0, counter=counter)
    with open(Path(out) / f"{run_id}.jsonl", "a") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
    return rec, retry


@needs_tok
def test_attempt_record_has_the_agreed_fields(tpl, tmp_path):
    rec, retry = attempt(tpl, tmp_path, [real("bash")[0]["ids"], bash("cat x"), "</think>\n\n" + SUBMIT],
                         counter=FakeCounter())
    assert not retry and rec["end_reason"] == "submitted" and rec["resolved"] is True and rec["budget"] is None
    assert rec["run_id"] == "r1" and rec["sampler"] == ep.SAMPLER and rec["seed"] == attempt_seed(TASK["docker_image"], 0)
    assert set(rec["malformed"]) == set(ep.MALFORMED) and rec["turns"] == len(rec["per_turn"]) == 3
    assert rec["grading"]["test_files_touched"] is False and rec["grading"]["fail_to_pass_total"] == 1
    assert rec["tool_seconds"] == sum(t["tool_s"] for t in rec["per_turn"])
    assert rec["tokens"]["server_reported_cached"] is not None
    for t in rec["per_turn"]:
        assert t["gen_t_start"] <= t["gen_t_first_token"] <= t["gen_t_end"]
        assert t["gen_energy_j"] == t["gen_counter_end"] - t["gen_counter_start"] == 2.5
        assert "tool_energy_j" in t
    assert rec["per_turn"][0]["tool_energy_j"] == 2.5 and rec["per_turn"][2]["tool_energy_j"] is None
    en = rec["energy"]
    assert en["attributable"] is True and en["gpu_j"] == en["counter_end"] - en["counter_start"] and en["idle_w_ref"] == 20
    with np.load(tmp_path / rec["episode_path"]) as z:
        assert z["input_ids"].dtype == np.int32 and z["model_mask"].dtype == np.bool_
        assert z["turn_spans"].dtype == np.int32 and z["turn_spans"].shape == (3, 2)
        assert z["command_spans"].shape == (2, 2) and len(z["tool_call_positions"]) == 3
        assert int(z["model_mask"].sum()) == rec["tokens"]["output"] and len(z["input_ids"]) == rec["max_context"]

    busy, _ = attempt(tpl, tmp_path, [bash("ls"), ("limit", "x " * 20)], index=1, concurrency=8, counter=FakeCounter())
    assert busy["energy"]["attributable"] is False and busy["energy"]["gpu_j"] is None
    assert busy["energy"]["counter_start"] is not None and busy["per_turn"][0]["gen_energy_j"] is None
    assert (busy["end_reason"], busy["resolved"]) == ("turn_limit", False)
    assert busy["grading"]["grading_error"] == "not_submitted" and type(busy["grading"]["test_files_touched"]) is bool


@needs_tok
def test_infra_fault_writes_an_error_record_and_asks_for_a_rerun(tpl, tmp_path):
    rt = FakeRuntime(begin_fault=True)
    rec, retry = attempt(tpl, tmp_path, [], runtime=rt)
    assert retry and rt.stopped and rec["end_reason"] == "error" and rec["grading"] is None
    assert rec["resolved"] is False and "no space left" in rec["error"] and "__error" in rec["attempt_id"]
    assert (tmp_path / rec["episode_path"]).exists()

    def dead(body):
        raise InfraFault("server: ConnectionResetError")

    run = {"run_id": "r1", "list": "pool200", "concurrency": 1, "out_dir": str(tmp_path), "idle_w_ref": None}
    rec, retry = run_attempt(task=TASK, profile="BF16", index=0, try_index=1, run=run, tpl=tpl, complete=dead,
                             runtime=FakeRuntime(), slot=0, wall_cap_s=3600.0)
    assert retry and rec["end_reason"] == "error" and rec["turns"] == 0 and rec["container_cpu_seconds"] == 1.5


# -- consumer check -------------------------------------------------------------------------------------------


@needs_tok
@pytest.mark.skipif(not INTEGRATION, reason="needs QTRACE_INTEGRATION_TREE (a tree with the analysis PRs merged)")
def test_readers_load_harness_output(tpl, tmp_path):
    bash_ids, submit_ids = real("bash")[0]["ids"], real("submit")[0]["ids"]
    tasks = [{"docker_image": f"namanjain12/pandas_final:{c * 40}", "repo_name": "pandas"} for c in "ab"]
    attempt(tpl, tmp_path, [], run_id="p0b_fake", runtime=FakeRuntime(begin_fault=True), task=tasks[0])
    for task in tasks:
        for profile in ("BF16", "Q4_K_M"):
            for index in range(3):
                replies = [bash_ids, submit_ids] if index < 2 else [bash_ids, ("limit", "loop " * 30)]
                attempt(tpl, tmp_path, replies, run_id="p0b_fake", profile=profile, index=index, task=task,
                        counter=FakeCounter())
            attempt(tpl, tmp_path, [bash_ids, submit_ids], run_id="p1_fake", list_="inrepo_test", profile=profile,
                    task=task, counter=FakeCounter())
    env = {**os.environ, "PYTHONPATH": INTEGRATION}
    p = subprocess.run([sys.executable, str(HERE / "consumer_readers.py"), str(tmp_path)], check=False, capture_output=True,
                       text=True, env=env, cwd=INTEGRATION, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert Path(out["reader_tree"]).resolve() == Path(INTEGRATION).resolve()
    assert out["p0_analysis"]["kept"] == 12 and out["p0_analysis"]["dropped"] == {"error": 1}
    assert out["p0_analysis"]["flagged_share"] == {"BF16": 0.0, "Q4_K_M": 0.0}
    assert out["exit_report"]["n_attempts"] == 13 and out["exit_report"]["n_error"] == 1
    assert out["exit_report"]["sampler_ok"] is True and set(out["exit_report"]["pilot_rates"]) == {"BF16", "Q4_K_M"}
    assert out["p0d"]["runs"] == 4 and out["p0d"]["pool_runs"] == 4 and out["p0d"]["n_error"] == 1
    assert all(e["calls"] == 2 and e["commands"] == 1 and e["turns"] == 2 for e in out["p0d"]["episodes"])
    assert out["energy_model"]["pool"] == 12 and out["energy_model"]["fit_profiles"] == {"BF16": 6, "Q4_K_M": 6}
    assert out["energy_model"]["pick_agreement_tasks"] == 2
    assert out["p1_select"]["tasks"] == {t["docker_image"]: 2 for t in tasks}
    assert out["p1_select"]["infra_error_excluded"] == {"pool200": 1}
    assert out["sft"]["episodes"] == 12 and min(out["sft"]["model_tokens"]) > 0
    assert out["p2_data"]["n_rows"] == 4 and len(out["p2_data"]["cells"]) == 2


def test_runner_resumes_only_finished_attempts(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("p0_run_attempts", HERE.parent / "scripts" / "p0_run_attempts.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    path = tmp_path / "r.jsonl"
    rows = [{"task_id": "t", "profile": "BF16", "attempt": 0, "end_reason": "error"},
            {"task_id": "t", "profile": "BF16", "attempt": 1, "end_reason": "turn_limit"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert runner.done_keys(path) == {("t", "BF16", 1)}  # an error row is retried on resume
    args = runner.parse_args(["--run-id", "r", "--task-list", "l.json", "--tasks-file", "t.jsonl", "--llama-server",
                              "s", "--tokenizer", "m", "--profiles", "BF16", "--gguf", "BF16=/x=y.gguf"])
    assert args.gguf == {"BF16": "/x=y.gguf"} and args.slots == 16 and args.cpus == 4.0 and args.memory == "16g"
    with pytest.raises(SystemExit):
        runner.parse_args(["--run-id", "r", "--task-list", "l", "--tasks-file", "t", "--llama-server", "s",
                           "--tokenizer", "m", "--profiles", "Q5_K"])


# -- review fixes ---------------------------------------------------------------------------------------------


class NoCpuRuntime(FakeRuntime):
    def cpu_seconds(self):
        return None  # e.g. a cgroup v1 host, where cpu.stat has no usage_usec


@needs_tok
def test_unreadable_container_cpu_is_an_error_not_zero(tpl, tmp_path):
    rec, retry = attempt(tpl, tmp_path, [bash("ls"), "</think>\n\n" + SUBMIT], runtime=NoCpuRuntime())
    assert rec["end_reason"] == "error" and "container CPU" in rec["error"] and not retry


def load_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("p0_run_attempts", HERE.parent / "scripts" / "p0_run_attempts.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


@pytest.mark.parametrize("run_id", ["pilot20.v2", "a/b", "", "x y"])
def test_run_id_must_survive_the_file_stem_rule(run_id):
    """p1_select.read_attempts takes run_id from the file name with splitext, so a '.' or '/' would not match."""
    with pytest.raises(SystemExit):
        load_runner().parse_args(["--run-id", run_id, "--task-list", "l", "--tasks-file", "t", "--llama-server", "s",
                                  "--tokenizer", "m", "--profiles", "BF16", "--gguf", "BF16=x"])


def test_partial_last_record_is_set_aside_before_resuming(tmp_path):
    runner = load_runner()
    path = tmp_path / "r.jsonl"
    whole = json.dumps({"task_id": "t", "profile": "BF16", "attempt": 0, "end_reason": "submitted"}) + "\n"
    path.write_text(whole + '{"task_id": "t", "profile": "BF16", "attempt": 1, "end_rea')
    runner.drop_partial_tail(path)
    assert path.read_text() == whole and runner.done_keys(path) == {("t", "BF16", 0)}
    assert (tmp_path / "r.jsonl.partial").read_text().startswith('{"task_id": "t", "profile": "BF16", "attempt": 1')
    runner.drop_partial_tail(path)  # a whole file is left alone
    assert path.read_text() == whole


def test_mac_counter_is_cumulative_with_constant_cost(monkeypatch):
    """The mac backend sums CLPC deltas itself: one tick sample per read, nothing kept per sample."""
    import types

    from qtrace.agent.energy_counter import MacCounter

    ticks = iter([{"GPU Energy": (0, "nJ")}, {"GPU Energy": (2_000_000_000, "nJ")},
                  {"GPU Energy": (5_000_000_000, "nJ")}, {"GPU Energy": (-(2**63), "nJ")}])

    class Src:
        def tick_sample(self):
            return next(ticks), None

    def interval_joules(prev, cur):
        out, bad = {}, []
        for k, (v, _) in cur.items():
            (bad.append(k) if v < 0 or prev[k][0] < 0 else out.__setitem__(k, (v - prev[k][0]) * 1e-9))
        return out, bad

    native = types.SimpleNamespace(sources=Src)
    meter = types.SimpleNamespace(interval_joules=interval_joules,
                                  by_component=lambda j: {"gpu": j["GPU Energy"]} if "GPU Energy" in j else {},
                                  component_of=lambda n: "gpu" if n == "GPU Energy" else None)
    monkeypatch.setitem(sys.modules, "qtrace.energy_mac", types.SimpleNamespace(_native=native, meter=meter))
    monkeypatch.setitem(sys.modules, "qtrace.energy_mac._native", native)
    monkeypatch.setitem(sys.modules, "qtrace.energy_mac.meter", meter)
    c = MacCounter()
    c.start()
    assert c.read_joules() == pytest.approx(2.0) and c.read_joules() == pytest.approx(5.0)
    with pytest.raises(RuntimeError, match="GPU Energy"):  # an invalid gpu reading is loud, never skipped
        c.read_joules()


def test_grading_a_submitted_attempt_does_not_deadlock_on_the_baseline(tmp_path, monkeypatch):
    """The runner builds the baseline loader with the grading lock; verify() must not hold it while loading."""
    import threading

    from qtrace.agent import r2e_grade, runtime_r2e

    runner = load_runner()
    monkeypatch.setattr(r2e_grade, "baseline_statuses", lambda image: {"t::a": "PASSED"})
    monkeypatch.setattr(runtime_r2e, "grade_fresh", lambda image, diff, expected, baseline: Grading(True, 1, 1, 0, 0))
    lock = threading.Lock()
    task = {**TASK, "expected_output_json": "{}"}
    rt = runtime_r2e.R2ERuntime(task, "n", 1.0, "1g", lock, runner.baseline_loader(task, tmp_path, lock))
    got = []
    t = threading.Thread(target=lambda: got.append(rt.verify(b"diff", None, submitted=True)), daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive(), "verify() deadlocked on the grading lock"
    assert got[0].resolved and (tmp_path / "namanjain12_pandas_final_aaaa.json").exists()


FAKE_SERVER = '''
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = sys.argv[1:]
opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("-") and not a[i + 1].startswith("-")}
slots = int(opt["-np"])
props = {"model_path": opt["-m"], "total_slots": slots, "default_generation_settings": {"n_ctx": int(opt["-c"]) // slots}}
ids = json.loads(os.environ["FAKE_REPLY_IDS"])

class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass
    def reply(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        self.reply({"status": "ok"} if self.path == "/health" else props)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply({"tokens": ids, "stop_type": "eos", "generation_settings": {k: v for k, v in body.items() if k != "prompt"},
                    "timings": {"predicted_n": len(ids), "prompt_n": len(body["prompt"]), "cache_n": 0,
                                "prompt_ms": 1.0, "predicted_ms": 1.0}})

ThreadingHTTPServer((opt["--host"], int(opt["--port"])), H).serve_forever()
'''


@needs_tok
def test_runner_end_to_end_with_a_fake_server(tpl, tmp_path, monkeypatch):
    """main(): server start and /props check, workers, records, episodes, resume. Docker is faked, no model runs."""
    import socket

    runner = load_runner()
    server = tmp_path / "llama-server"
    server.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
    server.chmod(0o755)
    with socket.socket() as s:  # a free port, never the M0 runner's
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("FAKE_REPLY_IDS", json.dumps(tpl.encode("</think>\n\n" + SUBMIT) + [tpl.im_end]))
    monkeypatch.setattr(runner, "R2ERuntime", lambda *a: FakeRuntime())
    monkeypatch.setattr(runner.signal, "signal", lambda *a: None)
    tasks = [{**TASK, "docker_image": f"namanjain12/pandas_final:{c * 40}"} for c in "ab"]
    (tmp_path / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (tmp_path / "list.json").write_text(json.dumps({"name": "pilot20", "ids": [t["docker_image"] for t in tasks]}))
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    argv = ["--run-id", "e2e", "--task-list", str(tmp_path / "list.json"), "--tasks-file", str(tmp_path / "tasks.jsonl"),
            "--profiles", "BF16", "--gguf", f"BF16={gguf}", "--llama-server", str(server), "--tokenizer", MODEL,
            "--attempts", "2", "--slots", "2", "--port", str(port), "--out", str(tmp_path / "out")]
    runner.main(argv)
    path = tmp_path / "out" / "e2e.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(recs) == 4 and {r["end_reason"] for r in recs} == {"submitted"} and all(r["resolved"] for r in recs)
    assert {r["concurrency"] for r in recs} == {2} and {r["list"] for r in recs} == {"pilot20"}
    assert all((tmp_path / "out" / r["episode_path"]).exists() for r in recs)
    runner.main(argv)  # resume: nothing left to run
    assert len(path.read_text().splitlines()) == 4
