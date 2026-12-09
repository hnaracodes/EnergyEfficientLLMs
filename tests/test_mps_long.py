"""qtrace.mps_long on CPU at small T: the MPS long-context patches give the stock loss and LoRA gradients.

Run:  python -m pytest tests/test_mps_long.py -q
"""

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_sft import load_script, lora_params, perturbed_lora_model, write_setup  # noqa: E402

from qtrace import mps_long, sft  # noqa: E402

T = 300  # 10 attention blocks of 32 rows, 3 DeltaNet/MLP pieces of 128 tokens (the last one short)


def loss_and_grads(model, ids, mask):
    model.zero_grad(set_to_none=True)
    loss = sft.episode_loss(model, {"input_ids": ids, "model_mask": mask}, loss_norm=64.0, chunk=50)
    loss.backward()
    return float(loss.detach()), [p.grad.clone() for p in lora_params(model)]


@pytest.fixture
def small_pieces(monkeypatch):
    """Block and segment sizes that split T, and the watermark env vars restored after the test."""
    monkeypatch.setattr(mps_long, "BLOCK", 32)
    monkeypatch.setattr(mps_long, "SEGMENT", 128)
    for name in mps_long.WATERMARKS:
        monkeypatch.delenv(name, raising=False)
    yield
    mps_long.uninstall()


def test_patched_loss_and_gradients_match_stock_on_cpu(small_pieces, monkeypatch):
    model = perturbed_lora_model()  # gradient checkpointing on, as in training
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 300, (1, T), generator=g)
    mask = torch.rand(T, generator=g) < 0.5
    ref_loss, ref_grads = loss_and_grads(model, ids, mask)

    pieces = []  # every block and piece goes through mps_long.checkpoint; record which kind ran
    stock_checkpoint = mps_long.checkpoint
    monkeypatch.setattr(mps_long, "checkpoint",
                        lambda fn, *a, **k: pieces.append(fn.__name__) or stock_checkpoint(fn, *a, **k))
    info = mps_long.install()
    loss, grads = loss_and_grads(model, ids, mask)
    mps_long.uninstall()

    assert {"_attn_block", "_delta_piece", "forward"} <= set(pieces)
    assert info == {"block": 32, "segment": 128, **mps_long.WATERMARKS}
    assert all(os.environ[k] == v for k, v in mps_long.WATERMARKS.items())
    assert loss == pytest.approx(ref_loss, rel=1e-5)
    assert len(grads) == len(ref_grads)
    for a, b in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    assert loss_and_grads(model, ids, mask)[0] == ref_loss  # uninstall puts the stock path back


def test_install_keeps_watermarks_already_set(small_pieces, monkeypatch):
    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
    info = mps_long.install()
    assert os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "1.0"
    assert info["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "1.0"


def test_trainer_leaves_cpu_runs_unpatched(tmp_path, monkeypatch):
    cfg_path, _ = write_setup(tmp_path)

    def refuse():
        raise AssertionError("mps_long.install called off MPS")

    monkeypatch.setattr(mps_long, "install", refuse)
    load_script().main(["--config", str(cfg_path), "--arm", "fewest_turns", "--seed", "0", "--allow-slow-kernels",
                        "--device", "cpu"])
    assert (tmp_path / "runs" / "fewest_turns_seed0" / "train_meta.json").exists()
