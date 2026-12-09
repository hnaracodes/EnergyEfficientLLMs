"""Long-context LoRA training of Qwen3.5 on Apple MPS (16K-48K tokens): opt-in patches, same math.

scripts/p1_train_lora.py calls install() only when the device is MPS; CUDA and CPU runs never import the patches.
Each one changes memory layout or summation order, not the computation:

- Attention: transformers' "sdpa" entry is replaced by query-blocked causal SDPA. On MPS the training path of
  stock SDPA builds the [heads, T, T] score matrix; at T = 16384 that is 16 * 16384^2 = 2^32 elements and MPS
  raises "tensors requiring 64-bit indexing are not supported". Each block of BLOCK query rows attends to keys
  [0, block end) under torch.utils.checkpoint, so one block's scores exist at a time.
- DeltaNet: MPS has no fla (it needs triton), so the 24 linear-attention layers run transformers'
  torch_chunk_gated_delta_rule. Its 64-token chunk loop reads x[:, :, i] from five full-length tensors and writes
  core_attn_out[:, :, i] in place; autograd turns each slice into a full-length gradient buffer, so backward is
  O(T^2 / 64) per layer. The patched copy unbinds the tensors once and stacks the chunk outputs once, and runs over
  SEGMENT-token pieces under checkpoint, passing the f32 recurrent state between them. SEGMENT is a multiple of
  the 64-token chunk, so no chunk spans a piece.
- MLP: each decoder MLP runs over SEGMENT-token pieces under checkpoint (it is per token, so the result is the
  same); its [T, 9216] activations were what ran out of memory at 32K once the DeltaNet op was fixed.
- Allocator: PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.95 and PYTORCH_MPS_LOW_WATERMARK_RATIO 0.7, unless already set,
  so an over-budget step fails with an out-of-memory error instead of swapping the machine. They are read when
  the MPS allocator starts, so install() must run before the first MPS tensor.

The DeltaNet patch edits transformers' function source at install time (written against transformers 5.23) and
raises if any edited line has changed.
"""

import inspect
import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BLOCK = 1024  # 16 heads x 1024 x 65536 = 2^30 scores per block at 64K, under the 2^32 MPS limit
SEGMENT = 8192  # a multiple of the delta rule's 64-token chunk
WATERMARKS = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.95", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.7"}

DELTA_EDITS = [
    ("core_attn_out = torch.zeros_like(new_values)", "chunk_outs = []"),
    ("    for i in range(num_chunks):\n",
     "    nv_, kc_, q_, ia_, k_ = (x.unbind(2) for x in (new_values, k_cumdecay, query, intra_chunk_attn, key))\n"
     "    for i in range(num_chunks):\n"),
    ("v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state",
     "v_new = nv_[i] - kc_[i] @ last_recurrent_state"),
    ("inter_chunk_attn = query[:, :, i] @ last_recurrent_state", "inter_chunk_attn = q_[i] @ last_recurrent_state"),
    ("core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new",
     "chunk_outs.append(inter_chunk_attn + ia_[i] @ v_new)"),
    ("+ key[:, :, i].transpose(-1, -2) @ v_new", "+ k_[i].transpose(-1, -2) @ v_new"),
    ("    # Discard the final state if not requested",
     "    core_attn_out = torch.stack(chunk_outs, dim=2)\n    # Discard the final state if not requested"),
]

_stock = {}  # what install() replaced, for uninstall()


def _attn_block(q, k, v, mask, scale):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


def blocked_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """transformers' sdpa attention function, query-blocked when T > BLOCK (training on the full sequence)."""
    from transformers.integrations.sdpa_attention import repeat_kv

    T = query.shape[2]
    if T <= BLOCK or dropout or key.shape[2] != T:  # decode or short inputs: the stock path
        return _stock["sdpa"](module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    n_rep = getattr(module, "num_key_value_groups", 1)
    key, value = repeat_kv(key, n_rep), repeat_kv(value, n_rep)
    pos = torch.arange(T, device=query.device)
    outs = []
    for s in range(0, T, BLOCK):
        e = min(s + BLOCK, T)
        mask = pos[None, :e] <= pos[s:e, None] if attention_mask is None else attention_mask[..., s:e, :e]
        outs.append(checkpoint(_attn_block, query[:, :, s:e], key[:, :, :e], value[:, :, :e], mask, scaling,
                               use_reentrant=False))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


def _patched_delta_rule(m):
    """transformers' torch_chunk_gated_delta_rule with DELTA_EDITS applied, compiled in the modeling module."""
    impl = inspect.getclosurevars(m.torch_chunk_gated_delta_rule).nonlocals["implementation"]
    src = inspect.getsource(impl)
    src = src[src.index("def "):]  # drop the hub-kernel decorator
    for old, new in DELTA_EDITS:
        if src.count(old) != 1:
            raise RuntimeError(f"transformers source changed, DeltaNet edit not applicable: {old!r}")
        src = src.replace(old, new)
    ns = dict(vars(m))
    exec(compile(src, "<patched torch_chunk_gated_delta_rule>", "exec"), ns)
    return ns["torch_chunk_gated_delta_rule"]


def _segmented(fn):
    def segmented(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kwargs):
        def _delta_piece(q, k, v, g, beta, state):
            return fn(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                      use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)

        T = query.shape[1]
        if T <= SEGMENT or cu_seqlens is not None:
            return fn(query, key, value, g=g, beta=beta, initial_state=initial_state,
                      output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                      cu_seqlens=cu_seqlens, **kwargs)
        # Segmented with or without grad: the first forward of a checkpointed layer needs the memory cap too.
        outs, state = [], initial_state
        for s in range(0, T, SEGMENT):
            e = s + SEGMENT
            out, state = checkpoint(_delta_piece, query[:, s:e], key[:, s:e], value[:, s:e], g[:, s:e],
                                    beta[:, s:e], state, use_reentrant=False)
            outs.append(out)
        return torch.cat(outs, dim=1), (state if output_final_state else None)

    return segmented


def _segmented_mlp(self, x):
    if x.shape[1] <= SEGMENT:
        return _stock["mlp"](self, x)
    return torch.cat([checkpoint(_stock["mlp"], self, x[:, s:s + SEGMENT], use_reentrant=False)
                      for s in range(0, x.shape[1], SEGMENT)], dim=1)


def install():
    """Apply the patches (idempotent) and the watermark defaults; returns the settings for train_meta.json."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    for name, value in WATERMARKS.items():
        os.environ.setdefault(name, value)
    if not _stock:
        delta = _segmented(_patched_delta_rule(m))
        _stock.update(sdpa=sdpa_attention_forward, delta=m.torch_chunk_gated_delta_rule, mlp=m.Qwen3_5MLP.forward)
        AttentionInterface.register("sdpa", blocked_sdpa)
        m.torch_chunk_gated_delta_rule = delta  # a module global, looked up per call
        m.Qwen3_5MLP.forward = _segmented_mlp
    return {"block": BLOCK, "segment": SEGMENT, **{k: os.environ[k] for k in WATERMARKS}}


def uninstall():
    """Put the stock functions back (the environment variables stay: the allocator has read them)."""
    if not _stock:
        return
    from transformers import AttentionInterface
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    AttentionInterface.register("sdpa", _stock["sdpa"])
    m.torch_chunk_gated_delta_rule = _stock["delta"]
    m.Qwen3_5MLP.forward = _stock["mlp"]
    _stock.clear()
