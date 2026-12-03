"""A Qwen3.5 agent episode kept as a token sequence (docs/04: "Episodes are token sequences", "Action format,
parsing, repair", "Runtimes, budgets, profiles").

The prompt is mantra-energy paper-2's (stephen122204/mantra-energy@ea88f6f: agent_protocol.SYSTEM, function_tools,
tool_result and swebench_workload.PROMPT), with Qwen3.5's native XML tool calls. The episode is never re-rendered
from messages: each turn appends the generated token ids, then the chat template's rendering of the tool
response(s) and the next generation prompt. Repairs travel inside <tool_response>, never as user messages.

Deviations from docs/04 and paper-2 that live in this module (the full list is docs/06_harness.md):
- Finish convention: paper-2's submit_answer function, declared after bash in the template's tool list. It must be
  the only call in its turn. Several bash calls in one turn are allowed and run in order (paper-2 allowed 8).
- Tool results keep paper-2's JSON body (status, turns_remaining, result {exit_code, output, truncated,
  timed_out}); output is cut in the middle to 10,000 characters as paper-2's BashTool does.
- The per-turn cap is 32,768 tokens (the model card's "adequate output length"; docs/04 names no value). A turn
  that reaches it counts as truncated_call and ends the attempt, as docs/04's budgets do.
- The issue #1 end_reason has no value for the per-turn cap or the 180 s tool timeout, so both are written as
  end_reason "turn_limit", with the exact limit in Episode.budget ("max_tokens_per_turn", "tool_timeout").
- A tool call is a tool_timeout only when it ran the full 180 s; a command that exits 124 sooner (the model's own
  `timeout 30 pytest`) is an ordinary result returned to the model.
- llama.cpp names repetition_penalty repeat_penalty; the llama.cpp samplers docs/04 does not name are pinned to
  their neutral values. Each turn's seed is sha256(attempt seed:turn).
- gen_t_first_token is gen_t_end minus the server's own decode time (timings.predicted_ms): the requests are not
  streamed, so the first token's arrival is not observed directly.
"""

import bisect
import hashlib
import itertools
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CTX = 65536
MAX_TURNS = 100
MAX_TOKENS_PER_TURN = 32768
TOOL_TIMEOUT_S = 180
MAX_OUTPUT_CHARS = 10000
# docs/04's names and values; this exact dict is the record's `sampler`.
SAMPLER = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
           "repetition_penalty": 1.0}
LLAMA_SAMPLER = {("repeat_penalty" if k == "repetition_penalty" else k): v for k, v in SAMPLER.items()}
# llama.cpp samplers docs/04 does not name, pinned to their neutral values so no server default is relied on.
NEUTRAL = {"frequency_penalty": 0.0, "typical_p": 1.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
           "mirostat": 0, "top_n_sigma": -1.0, "dynatemp_range": 0.0}
# issue #1's categories, in docs/04's order: missing or misnested closing tag; wrong function or parameter name;
# text after </tool_call>; call truncated at the token limit; no call and no final answer.
MALFORMED = ("misnested_tag", "wrong_name", "text_after_call", "truncated_call", "no_call_no_answer")
END_REASONS = ("submitted", "turn_limit", "context_limit", "infra_timeout", "error")

# paper-2, verbatim (agent_protocol.SYSTEM; BashTool context; function_tools).
SYSTEM = (
    "You are an agent solving one task with the tools provided. Call tools to inspect data and "
    "compute results; you will receive each result before your next turn. Base the answer only on "
    "tool results. When the results support the answer, call submit_answer with "
    '{"answer": <object in the format the task specifies>}; submit_answer must be the only call in '
    "that turn. Each turn is one response; the number of turns is limited, and each tool result "
    "reports turns_remaining."
)
TOOLS = [
    {"type": "function", "function": {
        "name": "bash",
        "description": f"Run one bash command in /testbed (no network; {TOOL_TIMEOUT_S} s limit; "
                       f"output over {MAX_OUTPUT_CHARS} characters is truncated in the middle).",
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "minLength": 1}},
                       "required": ["command"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "submit_answer",
        "description": "Submit the final answer. Must be the only call in its turn; ends the task.",
        "parameters": {"type": "object",
                       "properties": {"answer": {"type": "object",
                                                 "description": "Answer in the format the task specifies."}},
                       "required": ["answer"], "additionalProperties": False}}},
]
PARAMS = {"bash": {"command"}, "submit_answer": {"answer"}}

_THINK_END = "</think>"
_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]*)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAM = re.compile(r"\s*<parameter=([^>\n]*)>\n?(.*?)\n?</parameter>", re.DOTALL)


class InfraFault(Exception):
    """Server or container crash: the attempt is recorded as end_reason "error" and rerun fresh."""


@dataclass(frozen=True)
class Call:
    name: str
    args: dict
    start: int  # character offset of "<tool_call>" in the completion
    value_spans: dict  # parameter -> (start, end) character offsets of its value


@dataclass(frozen=True)
class Parsed:
    calls: tuple = ()
    category: str | None = None  # one of MALFORMED when the completion is malformed
    detail: str = ""


@dataclass(frozen=True)
class ToolResult:
    output: bytes  # stdout and stderr merged
    exit_code: int
    seconds: float
    fingerprint: str | None  # repo state after the call (qtrace.agent.fingerprint), outside the model's context


def _params(body, base):
    """[(name, value, (start, end))] in order, or None if anything but whitespace sits outside <parameter> blocks."""
    out, pos = [], 0
    for m in _PARAM.finditer(body):
        if body[pos:m.start()].strip():
            return None
        out.append((m.group(1).strip(), m.group(2), (base + m.start(2), base + m.end(2))))
        pos = m.end()
    return out if not body[pos:].strip() else None


def parse(text):
    """Parse one completion (its EOS removed). Strict: anything ambiguous is malformed, never guessed."""
    if _THINK_END not in text:
        if "<tool_call>" in text or "<function=" in text:
            return Parsed(category="misnested_tag", detail="tool call inside an unclosed <think> block")
        return Parsed(category="no_call_no_answer", detail="no </think> and no tool call")
    off = text.index(_THINK_END) + len(_THINK_END)
    answer = text[off:]
    start = answer.find("<tool_call>")
    if start < 0:
        if "<function=" in answer or "</tool_call>" in answer:
            return Parsed(category="misnested_tag", detail="<function> without a <tool_call> wrapper")
        return Parsed(category="no_call_no_answer", detail="no tool call and no submit_answer")
    calls, pos = [], start
    while True:
        m = _CALL.match(answer, pos)
        if not m:
            return Parsed(category="misnested_tag", detail="unclosed or misnested <tool_call>/<function>/<parameter>")
        name, args = m.group(1).strip(), _params(m.group(2), off + m.start(2))
        if args is None:
            return Parsed(category="misnested_tag", detail="text or tags outside <parameter> blocks")
        if name not in PARAMS:
            return Parsed(category="wrong_name", detail=f"unknown function {name!r}")
        names = sorted(n for n, _, _ in args)  # a list, so a repeated parameter is caught instead of overwritten
        if names != sorted(PARAMS[name]) or (name == "bash" and not args[0][1].strip()):
            return Parsed(category="wrong_name", detail=f"{name} takes exactly {sorted(PARAMS[name])}, got {names}")
        calls.append(Call(name, {n: v for n, v, _ in args}, off + m.start(), {n: s for n, _, s in args}))
        pos = m.end()
        rest = answer[pos:]
        if rest.lstrip().startswith("<tool_call>"):
            pos += len(rest) - len(rest.lstrip())
            continue
        if rest.strip():
            return Parsed(category="text_after_call", detail=f"{len(rest.strip())} characters after </tool_call>")
        break
    if len(calls) > 1 and any(c.name == "submit_answer" for c in calls):
        return Parsed(category="wrong_name", detail="submit_answer mixed with other calls")
    return Parsed(calls=tuple(calls))


def truncate_middle(text, limit=MAX_OUTPUT_CHARS):
    """paper-2 BashTool: keep both ends, say how much was cut."""
    if len(text) <= limit:
        return text, False
    half = limit // 2
    return text[:half] + f"\n[... {len(text) - limit} characters omitted ...]\n" + text[-half:], True


def tool_body(status, payload, turns_remaining):
    """paper-2 Conversation.tool_result / feedback body, as JSON."""
    body = {"status": status, "turns_remaining": turns_remaining}
    body["result" if status == "ok" else "error"] = payload
    return json.dumps(body, sort_keys=True, allow_nan=False)


def turn_seed(seed, turn):
    return int.from_bytes(hashlib.sha256(f"{seed}:{turn}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def _byte_decoder():
    """GPT-2 byte-level BPE: the character each byte is written as in the vocabulary, inverted."""
    bs = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    cs, n = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


class Template:
    """HF tokenizer and chat template of Qwen3.5-4B: renders the initial prompt and the tool-response suffixes."""

    def __init__(self, model_dir):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.lock = threading.Lock()
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.chat_template_sha256 = hashlib.sha256(self.tok.chat_template.encode()).hexdigest()
        meta = Path(model_dir) / ".cache" / "huggingface" / "download" / "tokenizer.json.metadata"
        # hf download writes the commit it fetched as the first line; None for a folder from elsewhere
        self.revision = meta.read_text().splitlines()[0] if meta.exists() else None
        self._added = {i: t for t, i in self.tok.get_added_vocab().items()}
        self._bytes = _byte_decoder()

    def encode(self, text):
        with self.lock:
            return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        with self.lock:
            return self.tok.decode(ids, skip_special_tokens=False)

    def token_bytes(self, ids):
        """The bytes each token stands for, so character offsets can be mapped to token positions."""
        with self.lock:
            pieces = self.tok.convert_ids_to_tokens(ids)
        return [self._added[i].encode() if i in self._added else bytes(self._bytes[c] for c in p)
                for i, p in zip(ids, pieces, strict=True)]

    def render(self, messages, **kw):
        with self.lock:
            return self.tok.apply_chat_template(messages, tokenize=False, enable_thinking=True, **kw)

    def initial(self, user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return self.render(msgs, tools=TOOLS, add_generation_prompt=True)

    def tool_suffix(self, contents):
        """Text the template puts after an assistant turn's <|im_end|> for these tool messages, plus the next
        generation prompt. Taken as a difference of two renderings, so it follows the template exactly (trim,
        grouping into one user turn, the '<think>\\n' generation prompt)."""
        base = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        a = self.render(base, add_generation_prompt=False)
        b = self.render(base + [{"role": "tool", "content": c} for c in contents], add_generation_prompt=True)
        if not (a.endswith("<|im_end|>\n") and b.startswith(a)):
            raise RuntimeError("chat template lost its prefix property; the suffix rule no longer holds")
        return b[len(a) - 1:]


def token_offsets(tpl, ids, text):
    """Byte offset where each token starts (plus the end), or None if the tokens do not decode to `text`."""
    pieces = tpl.token_bytes(ids)
    if b"".join(pieces).decode("utf-8", errors="replace") != text:
        return None  # a sample that is not valid UTF-8 on its own; its spans are left out
    return list(itertools.accumulate((len(p) for p in pieces), initial=0))


def char_span_to_tokens(starts, text, s, e):
    """[first, end) token indices covering characters [s, e) of text, given token_offsets()."""
    bs, be = len(text[:s].encode()), len(text[:e].encode())
    return bisect.bisect_right(starts, bs) - 1, bisect.bisect_left(starts, be)


@dataclass
class Episode:
    """Everything one attempt's turn loop produced; survives an exception so an error record can be written."""

    seq: list = field(default_factory=list)
    turn_spans: list = field(default_factory=list)  # [start, end) of sampled tokens, each turn's EOS included
    tool_response_spans: list = field(default_factory=list)  # [start, end) of what the harness appended after a turn
    tool_call_positions: list = field(default_factory=list)  # the <tool_call> token of every parsed call
    command_spans: list = field(default_factory=list)  # [start, end) of every bash command value
    per_turn: list = field(default_factory=list)
    malformed: dict = field(default_factory=lambda: dict.fromkeys(MALFORMED, 0))
    malformed_raw: list = field(default_factory=list)
    repairs: int = 0
    tool_calls: int = 0
    tokens: dict = field(default_factory=lambda: {"output": 0, "input_uncached": 0, "input_cached": 0,
                                                  "server_reported_cached": 0})
    end_reason: str | None = None
    budget: str | None = None  # the exact limit hit: turns, context, max_tokens_per_turn, tool_timeout, wall_clock
    server_sampler: dict | None = None
    span_map_failures: int = 0

    def arrays(self):
        """The episode .npz contents (issue #1): int32 ids and spans, a bool mask true exactly on sampled tokens."""
        mask = np.zeros(len(self.seq), dtype=bool)
        for s, e in self.turn_spans:
            mask[s:e] = True

        def spans(x):
            return np.asarray(x, dtype=np.int32).reshape(-1, 2)

        return {"input_ids": np.asarray(self.seq, dtype=np.int32), "model_mask": mask,
                "tool_call_positions": np.asarray(self.tool_call_positions, dtype=np.int32),
                "command_spans": spans(self.command_spans), "turn_spans": spans(self.turn_spans),
                "tool_response_spans": spans(self.tool_response_spans)}


def _read(counter):
    return None if counter is None else counter.read_joules()


def _delta(c0, c1, attributable):
    return c1 - c0 if attributable and c0 is not None and c1 is not None else None


def _end(ep, reason, budget):
    ep.end_reason, ep.budget = reason, budget
    return ep


def _mark_calls(ep, tpl, ids, text, calls, offset):
    """Token positions of each parsed call's <tool_call> and of each bash command value."""
    starts = token_offsets(tpl, ids, text)
    if starts is None:
        ep.span_map_failures += 1
        return
    for c in calls:
        first, _ = char_span_to_tokens(starts, text, c.start, c.start + len("<tool_call>"))
        ep.tool_call_positions.append(offset + first)
        if c.name == "bash":
            a, b = char_span_to_tokens(starts, text, *c.value_spans["command"])
            ep.command_spans.append([offset + a, offset + b])


def _turn_record(turn, n_predict, r, gen, new, start, t_gen, c_gen):
    tm = r.get("timings") or {}
    tg0, tg1 = t_gen
    pred_ms = tm.get("predicted_ms")
    first = None
    if gen:
        first = tg1 - pred_ms / 1000 if isinstance(pred_ms, (int, float)) else tg0
        first = min(max(first, tg0), tg1)
    return {"turn": turn, "n_predict": n_predict, "stop_type": r.get("stop_type"),
            "output_tokens": len(gen), "input_uncached": new, "input_cached": start - new,
            "context_len": start + len(gen), "server_reported_cached": tm.get("cache_n"),
            "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_ms": pred_ms,
            "gen_s": round(tg1 - tg0, 3), "gen_t_start": round(tg0, 3), "gen_t_first_token": None if first is None else round(first, 3),
            "gen_t_end": round(tg1, 3), "gen_counter_start": c_gen[0], "gen_counter_end": c_gen[1],
            "gen_energy_j": c_gen[2], "tool_s": 0.0, "tool_counter_start": None, "tool_counter_end": None,
            "tool_energy_j": None, "malformed": None, "submit": False, "tools": []}


def _run_calls(ep, t, runtime, calls, turns_left, counter, attributable):
    """Run the bash calls in order. Returns the tool-response bodies, or None if one hit the tool timeout."""
    contents, c0 = [], _read(counter)
    for c in calls:
        res = runtime.tool(c.args["command"])
        ep.tool_calls += 1
        text = res.output.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        output, cut = truncate_middle(text)
        t["tool_s"] += res.seconds
        t["tools"].append({"command": c.args["command"], "exit_code": res.exit_code, "seconds": round(res.seconds, 3),
                           "output_chars": len(text), "output_truncated": cut, "fingerprint": res.fingerprint})
        if res.exit_code == 124 and res.seconds >= TOOL_TIMEOUT_S:
            contents = None
            break
        contents.append(tool_body("ok", {"exit_code": res.exit_code, "output": output, "truncated": cut,
                                         "timed_out": False}, turns_left))
    c1 = _read(counter)
    t.update(tool_s=round(t["tool_s"], 3), tool_counter_start=c0, tool_counter_end=c1,
             tool_energy_j=_delta(c0, c1, attributable))
    return contents


def run_episode(ep, tpl, complete, runtime, *, slot, seed, t0, wall_cap_s, counter=None, attributable=False,
                log=None):
    """The turn loop, from ep.seq (the rendered initial prompt) to an end_reason. Budgets end the attempt as a failure.

    complete(body) -> llama-server /completion response; runtime.tool(command) -> ToolResult. Input tokens are
    counted from the stored sequence under full prefix reuse, per request sent, so a tool response appended just
    before a budget ends the attempt is not charged. Raises InfraFault on a server or container fault.
    """
    new = len(ep.seq)
    for turn in range(MAX_TURNS):
        if time.time() - t0 > wall_cap_s:
            return _end(ep, "infra_timeout", "wall_clock")
        room = CTX - len(ep.seq)
        if room <= 0:
            return _end(ep, "context_limit", "context")
        n_predict = min(MAX_TOKENS_PER_TURN, room)
        body = {"prompt": ep.seq, "n_predict": n_predict, "cache_prompt": True, "return_tokens": True,
                "id_slot": slot, "seed": turn_seed(seed, turn), **LLAMA_SAMPLER, **NEUTRAL}
        c0, tg0 = _read(counter), time.time()
        r = complete(body)
        tg1, c1 = time.time(), _read(counter)
        gen = r.get("tokens") or []
        if r.get("stop_type") not in ("eos", "limit") or not gen or len(gen) != (r.get("timings") or {}).get(
                "predicted_n"):
            raise InfraFault(f"unexpected completion: stop_type={r.get('stop_type')} tokens={len(gen)}")
        if ep.server_sampler is None:  # what the server says it used, next to what was sent
            gs = r.get("generation_settings") or {}
            ep.server_sampler = {k: gs.get(k) for k in (*LLAMA_SAMPLER, *NEUTRAL, "seed")}
        start = len(ep.seq)
        t = _turn_record(turn, n_predict, r, gen, new, start, (tg0, tg1), (c0, c1, _delta(c0, c1, attributable)))
        ep.per_turn.append(t)
        ep.tokens["output"] += len(gen)
        ep.tokens["input_uncached"] += new
        ep.tokens["input_cached"] += start - new
        cached = t["server_reported_cached"]
        sr = ep.tokens["server_reported_cached"]
        ep.tokens["server_reported_cached"] = None if sr is None or cached is None else sr + cached
        ep.turn_spans.append([start, start + len(gen)])
        ep.seq = ep.seq + gen  # a new list: the prompts already sent stay as they were
        if r["stop_type"] != "eos":
            if n_predict == MAX_TOKENS_PER_TURN:
                ep.malformed["truncated_call"] += 1
                t["malformed"] = "truncated_call"
                ep.malformed_raw.append({"turn": turn, "category": "truncated_call", "detail": f"{len(gen)} tokens",
                                         "text": tpl.decode(gen)})
                return _end(ep, "turn_limit", "max_tokens_per_turn")
            return _end(ep, "context_limit", "context")
        ids = gen[:-1]
        text = tpl.decode(ids)
        p = parse(text)
        turns_left = MAX_TURNS - turn - 1
        if p.category:
            ep.malformed[p.category] += 1
            ep.repairs += 1
            t["malformed"] = p.category
            ep.malformed_raw.append({"turn": turn, "category": p.category, "detail": p.detail, "text": text})
            contents = [tool_body("error", f"malformed call ({p.detail}), try again. Call a tool or submit_answer.",
                                  turns_left)]
        else:
            _mark_calls(ep, tpl, ids, text, p.calls, start)
            if p.calls[0].name == "submit_answer":
                t["submit"] = True
                return _end(ep, "submitted", None)
            contents = _run_calls(ep, t, runtime, p.calls, turns_left, counter, attributable)
            if contents is None:
                return _end(ep, "turn_limit", "tool_timeout")
        if log:
            log(f"turn {turn}: gen {len(gen)} ctx {len(ep.seq)} "
                f"{t['malformed'] or [c['exit_code'] for c in t['tools']]}")
        prefix = "" if gen[-1] == tpl.im_end else "<|im_end|>"
        suffix = tpl.encode(prefix + tpl.tool_suffix(contents))
        ep.tool_response_spans.append([len(ep.seq), len(ep.seq) + len(suffix)])
        ep.seq = ep.seq + suffix
        new = len(suffix)
    return _end(ep, "turn_limit", "turns")
