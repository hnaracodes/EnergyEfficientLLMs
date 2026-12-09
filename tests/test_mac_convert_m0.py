"""mac/m0/convert_m0.py on a synthetic runner folder: two attempts, one infra fault, an energy log with a sleep and
an awake gap, a run log with round markers, and partial last lines in every appended file. Needs the harness
(qtrace.agent from #20 and #8; skipped without it) and QTRACE_QWEN35_4B, a Qwen/Qwen3.5-4B folder (CPU only).
"""

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mac" / "m0"))
pytest.importorskip("qtrace.agent.episode", reason="needs the R2E-Gym harness (#20, #8)")

import convert_m0  # noqa: E402
from qtrace.agent.episode import Template, tool_body  # noqa: E402

TOK = Path(os.environ.get("QTRACE_QWEN35_4B", "/nonexistent"))
T = 1_800_000_000.0
TASK = "namanjain12/orange3_final:4ab6177446ca9f8897f22cd71257e7d7ab134843"
CALL = ("<think>\nlook\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls /testbed\n</parameter>\n"
        "</function>\n</tool_call>")
SUBMIT = ("<think>\nok\n</think>\n\n<tool_call>\n<function=submit_answer>\n<parameter=answer>\n{}\n</parameter>\n"
          "</function>\n</tool_call>")
NO_CALL = "<think>\nhm\n</think>\n\nI am done."


def episode(tpl, turns):
    """(tokens, spans, runner turns) from [(text, eos, t0)]; each turn but the last gets a tool response."""
    seq = tpl.encode(tpl.initial("fix the issue"))
    spans, out = [], []
    for i, (text, eos, t0) in enumerate(turns):
        gen = tpl.encode(text) + ([tpl.im_end] if eos else [])
        spans.append([len(seq), len(seq) + len(gen)])
        seq = seq + gen
        t = {"turn": i, "n_predict": 32768, "n_gen": len(gen), "stop_type": "eos" if eos else "limit",
             "context": len(seq), "prompt_n": 10, "cache_n": 5, "prompt_ms": 100.0, "predicted_ms": 2000.0,
             "gen_s": 4.0, "gen_t0": t0, "gen_t1": t0 + 4.0}
        if text == CALL:
            t["calls"] = [{"command": "ls /testbed", "exit": 0, "seconds": 1.5, "t0": t0 + 4.1, "chars": 12,
                           "truncated": False, "fingerprint": "ab"}]
        elif text == NO_CALL:
            t["malformed"] = "no_call"
        elif text == SUBMIT:
            t["submit"] = True
        out.append(t)
        if i < len(turns) - 1:
            seq = seq + tpl.encode(tpl.tool_suffix([tool_body("ok", {"exit_code": 0}, 99 - i)]))
    return seq, spans, out


def source(tokens, spans, turns, **kw):
    prompt = spans[0][0]
    new = [prompt] + [spans[i][0] - spans[i - 1][1] for i in range(1, len(spans))]
    rec = {"task_id": TASK, "profile": "BF16", "attempt": 0, "seed": convert_m0.attempt_seed(TASK, 0),
           "setup_s": 3.0, "stop_reason": "submitted", "submitted": True, "turns": len(turns), "repairs": 1,
           "tool_calls": 1, "malformed": {"misnested_close": 0, "wrong_name": 0, "text_after_call": 0,
                                          "truncated": 0, "no_call": 1},
           "malformed_raw": [{"turn": 1, "category": "no_call", "detail": "x", "text": NO_CALL}],
           "output_tokens": sum(e - s for s, e in spans), "ideal_uncached": sum(new),
           "ideal_cached": sum(s for s, _ in spans) - sum(new), "max_context": len(tokens),
           "server_sampler": {"seed": 1}, "container_cpu_s": 4.0, "graded_resolved": True, "resolved": True,
           "f2p_ok": 1, "f2p_total": 1, "p2p_ok": 3, "p2p_total": 3, "tests_timed_out": False,
           "test_files_touched": False, "grading_error": None, "grade_s": 5.0, "final_diff": "d",
           "final_diff_chars": 1, "wall_s": 60.0, "t_start": turns[0]["gen_t0"] - 5,
           "t_end": turns[-1]["gen_t1"] + 6, "gguf": "qwen3.5-4b-nomtp-BF16.gguf", "gguf_sha256": "a3f9",
           "llama_commit": "b1b770d90", "slots": 8, "ctx": 65536, "max_turns": 100, "max_tokens_per_turn": 32768,
           "tool_timeout_s": 180, "sampler": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                              "presence_penalty": 0.0, "repeat_penalty": 1.0},
           "container": {"cpus": 2.0, "memory": "2g"}, "prompt": "p2", "infra_retries": 0}
    return {**rec, **kw}


def write_lines(path, rows, partial):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + partial)


@pytest.fixture(scope="module")
def tpl():
    if not TOK.exists():
        pytest.skip("needs QTRACE_QWEN35_4B (a Qwen/Qwen3.5-4B folder)")
    return Template(TOK)


def test_convert(tmp_path, tpl):
    src = tmp_path / "pilot"
    (src / "episodes").mkdir(parents=True)
    a = episode(tpl, [(CALL, True, T + 150), (NO_CALL, True, T + 160), (SUBMIT, True, T + 170)])
    b = episode(tpl, [(CALL, True, T + 250), ("<think>\n" + "x" * 50, False, T + 290)])
    recs = [source(*a), source(*b, profile="Q4_K_M", stop_reason="max_tokens_per_turn", submitted=False,
                                resolved=False, repairs=0, gguf="qwen3.5-4b-nomtp-Q4_K_M.gguf",
                                malformed={"misnested_close": 0, "wrong_name": 0, "text_after_call": 0,
                                           "truncated": 1, "no_call": 0},
                                malformed_raw=[{"turn": 1, "category": "truncated", "detail": "y", "text": "x"}])]
    for r, (tokens, spans, turns) in zip(recs, (a, b), strict=True):
        name = f"{r['profile']}__{r['attempt']}.json.gz"
        r["tokens_path"] = f"runs/pilot20/episodes/{name}"
        with gzip.open(src / "episodes" / name, "wt") as f:
            json.dump({"record_key": name, "tokens": tokens, "model_spans": spans, "turns": turns,
                       "diff": "diff --git a/test/test_x.py b/test/test_x.py\n"}, f)
    write_lines(src / "attempts.jsonl", recs, '{"task_id": "half')
    write_lines(src / "infra_faults.jsonl", [{"task_id": TASK, "profile": "BF16", "attempt": 1, "try_": 0,
                                              "error": "container died", "at": "2027-01-15T08:00:00+00:00"}], "")
    # 1 W GPU idle until T+130, then 10 W. Asleep between T+161 and T+168 (no samples, no energy); a logger gap
    # while awake between T+260 and T+280 (no samples, energy still counted).
    rows, g = [{"start": T, "soc_source": "CLPC Energy Counters"}], 0.0
    for k in range(1, 801):
        t = T + k * 0.5
        g += (1.0 if t <= T + 130 else 0.0 if T + 161 < t <= T + 168 else 10.0) * 0.5
        if not (T + 260 < t < T + 280 or T + 161 < t < T + 168):
            rows.append({"t": t, "j": {"cpu": 0.0, "gpu": g, "ane": 0.0, "dram": 0.0, "dcs": 0.0, "package": 2 * g},
                         "pstr_w": 9.0})
    write_lines(src / "energy.jsonl", rows, '{"t": 1')
    (src / "tasks.jsonl").write_text(json.dumps({"docker_image": TASK, "repo_name": "orange3"}) + "\n")
    (src / "list.json").write_text(json.dumps({"name": "pilot20", "ids": [TASK]}))

    # Q4_K_M attempt 0 ran in round 2 (a round-1 attempt rerun there): the run log, not the index, decides
    iso = convert_m0.iso
    (tmp_path / "pilot.log").write_text(f"idle baseline start {iso(T)}Z\nround 1 {iso(T + 120)}\n[x] line\n"
                                        f"round 2 {iso(T + 200)}\n")
    s = convert_m0.main(["--src", str(src), "--tasks-file", str(src / "tasks.jsonl"), "--task-list",
                         str(src / "list.json"), "--tokenizer", str(TOK), "--out", str(tmp_path / "out")])
    out = [json.loads(x) for x in (tmp_path / "out" / "attempts" / "m0_pilot20.jsonl").read_text().splitlines()]
    assert [r["end_reason"] for r in out] == ["submitted", "turn_limit", "error"]
    ok, cut, err = out
    assert ok["resolved"] and ok["grading"]["pass_to_pass_ok"] == 3 and ok["malformed"]["no_call_no_answer"] == 1
    assert [t["malformed"] for t in ok["per_turn"]] == [None, "no_call_no_answer", None]
    assert ok["tool_seconds"] == 1.5 and ok["per_turn"][0]["tools"][0]["exit_code"] == 0
    assert cut["budget"] == "max_tokens_per_turn" and cut["per_turn"][1]["malformed"] == "truncated_call"
    assert cut["grading"] == {"resolved": False, "fail_to_pass_ok": 0, "fail_to_pass_total": 0, "pass_to_pass_ok": 0,
                              "pass_to_pass_total": 0, "tests_timed_out": False, "test_files_touched": True,
                              "grading_error": "not_submitted"}
    assert cut["m0"]["test_grading"]["p2p_ok"] == 3
    assert err["grading"] is None and err["attempt_id"].startswith(ok["attempt_id"][:-1] + "1__error")

    z = np.load(tmp_path / "out" / "attempts" / ok["episode_path"])
    ids = z["input_ids"].tolist()
    assert z["model_mask"].sum() == ok["tokens"]["output"] and len(z["turn_spans"]) == 3
    assert len(z["tool_response_spans"]) == 2 and len(z["tool_call_positions"]) == 2
    assert tpl.decode(ids[slice(*z["command_spans"][0])]) == "ls /testbed"
    assert all(tpl.decode([ids[p]]) == "<tool_call>" for p in z["tool_call_positions"])

    assert s["idle_w_ref"]["gpu"] == pytest.approx(1.0) and s["parser_mismatches"] == 0
    assert ok["energy"]["attributable"] is False and ok["energy"]["idle_w_ref"] == pytest.approx(1.0)
    assert ok["per_turn"][0]["gen_counter_end"] - ok["per_turn"][0]["gen_counter_start"] == pytest.approx(40.0)
    blocks = {b["profile"]: b for b in s["blocks"]}
    bf = blocks["BF16"]  # gen windows T+150 to T+174, asleep T+161 to T+168
    assert bf["round"] == 1 and bf["sleep_s"] == pytest.approx(7.0) and ok["m0"]["sleep_s"] == pytest.approx(7.0)
    assert bf["gpu"]["j"] == pytest.approx(170.0) and bf["package"]["j"] == pytest.approx(340.0)
    assert bf["gpu"]["j_idle_subtracted"] == pytest.approx(153.0)  # 1 W idle over 17 awake seconds
    assert bf["gpu"]["j_per_resolved"] == pytest.approx(170.0)
    q4 = blocks["Q4_K_M"]  # T+250 to T+294; the awake logger gap keeps its energy
    assert q4["round"] == 2 and q4["sleep_s"] == 0 and q4["gpu"]["j"] == pytest.approx(440.0)
    assert q4["gpu"]["j_per_resolved"] is None and q4["gpu"]["j_per_attempt"] == pytest.approx(440.0)
    assert s["profiles"]["BF16"]["gpu"]["j"] == pytest.approx(170.0)
