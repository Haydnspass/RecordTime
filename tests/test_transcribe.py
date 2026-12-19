from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime.pedal import as_pedal
from recordtime.transcribe import FeatureConfig, log_mel, note_targets
from recordtime.transcribe.evaluate import detect_onsets, score_onsets

if TYPE_CHECKING:
    from pathlib import Path

torch = pytest.importorskip("torch")


def test_log_mel_is_causal_and_streamable():
    cfg = FeatureConfig()
    rng = np.random.default_rng(0)
    audio = rng.normal(size=cfg.sample_rate).astype(np.float32)
    full = log_mel(audio, cfg)
    assert full.shape == (cfg.n_frames(len(audio)), cfg.n_mels)
    # frame t only depends on samples up to t * hop
    t = 40
    changed = audio.copy()
    changed[t * cfg.hop + 1 :] = 0.0
    np.testing.assert_allclose(log_mel(changed, cfg)[: t + 1], full[: t + 1], atol=1e-5)
    # a tone shows up in the mel band of its frequency
    tone = np.sin(2 * np.pi * 440 * np.arange(cfg.sample_rate) / cfg.sample_rate)
    peak_band = int(np.argmax(log_mel(tone, cfg)[-1]))
    silent_band = int(np.argmax(log_mel(np.zeros(cfg.sample_rate), cfg)[-1]))
    assert peak_band != silent_band


@pytest.mark.parametrize("n_samples", [0, 1, 159, 160, 1023, 1024, 16_000, 16_037])
def test_torch_log_mel_matches_numpy(n_samples: int):
    """The on-device frontend gives the NumPy features, frame for frame."""
    from recordtime.transcribe.features_torch import log_mel_torch

    cfg = FeatureConfig()
    rng = np.random.default_rng(n_samples)
    audio = (0.3 * rng.standard_normal((2, n_samples))).astype(np.float32)
    audio[1, : n_samples // 2] = 0.0  # silence too: log of the floor
    got = log_mel_torch(torch.from_numpy(audio), cfg).numpy()
    want = np.stack([log_mel(a, cfg) for a in audio])
    assert got.shape == want.shape == (2, cfg.n_frames(n_samples), cfg.n_mels)
    np.testing.assert_allclose(got, want, atol=5e-4, rtol=1e-5)


def test_note_targets_with_pedal_and_clip_start():
    # A4 struck at 0.10 s, released at 0.30 s while the pedal is down until 0.50 s;
    # C4 struck before the clip (-0.2 s) and still sounding
    notes = np.array([[0.10, 0.30, 69, 100], [-0.20, 0.15, 60, 64]])
    pedal = as_pedal([(0.0, 127), (0.50, 0)])
    t = note_targets(notes, 100, 100.0, pedal=pedal)
    a4, c4 = 69 - 21, 60 - 21
    assert t.onset[10:12, a4].tolist() == [1.0, 1.0]  # onsets span 2 frames
    assert t.onset[12, a4] == 0.0
    assert t.velocity[10, a4] == pytest.approx(100 / 127)
    assert t.frame[10:50, a4].all()
    assert t.offset[50, a4] == 1.0
    assert not t.frame[51:, a4].any()
    assert t.onset[:, c4].sum() == 0  # no onset inside the clip
    assert t.frame[0, c4] == 1.0  # but it sounds (pedal down)


def test_onset_scores():
    true = np.array([[1.0, 60], [2.0, 60], [2.0, 64]])
    detected = np.array([[1.02, 60], [2.2, 60], [2.01, 64], [3.0, 70]])
    s = score_onsets(detected, true, tolerance_s=0.05)
    assert (s.n_true, s.n_detected) == (3, 4)
    assert s.precision == pytest.approx(2 / 4)
    assert s.recall == pytest.approx(2 / 3)
    assert s.mean_offset_ms == pytest.approx(15.0)
    prob = np.zeros((10, 88))
    prob[3:6, 60 - 21] = 0.9  # one onset, held above threshold for 3 frames
    np.testing.assert_allclose(detect_onsets(prob, 100.0), [[0.03, 60]])


def test_model_is_causal_and_streams_like_offline():
    from recordtime.transcribe.model import ModelConfig, Transcriber, delay, loss

    torch.manual_seed(0)
    model = Transcriber(ModelConfig(channels=4, hidden=16, lookahead=2)).eval()
    x = torch.randn(1, 50, 229)
    full = model(x)
    state, parts = None, []
    for start in range(0, 50, 7):
        out, state = model.stream(x[:, start : start + 7], state)
        parts.append(out["onset"])
    torch.testing.assert_close(torch.cat(parts, 1), full["onset"], atol=1e-5, rtol=1e-4)
    y = x.clone()
    y[:, 30:] = torch.randn(1, 20, 229)
    torch.testing.assert_close(model(y)["onset"][:, :30], full["onset"][:, :30])
    # predictions are aligned back by the lookahead
    assert model.predict(x)["onset"].shape == (1, 50, 88)
    assert (model.predict(x)["onset"][:, -2:] == 0).all()
    t = torch.zeros(1, 5, 88)
    t[0, 1, 3] = 1
    assert delay(t, 2)[0, 3, 3] == 1
    targets = {h: torch.zeros(1, 50, 88) for h in ("onset", "frame", "offset", "velocity")}
    assert set(loss(full, targets, 2)) == {"onset", "frame", "offset", "velocity"}
    restored = Transcriber.load(model.checkpoint()).eval()
    torch.testing.assert_close(restored(x)["onset"], full["onset"])


def test_training_runs_and_learns(tmp_path: Path, toy_score_midi: Path):
    """A few steps on a rendered toy benchmark: the loop runs end to end."""
    from recordtime.benchmark import PieceSpec, build_benchmark, make_renderer_factory
    from recordtime.transcribe.data import ClipDataset, benchmark_pairs
    from recordtime.transcribe.model import ModelConfig
    from recordtime.transcribe.train import TrainConfig, evaluate_files, train

    bench = build_benchmark(
        tmp_path / "b",
        [PieceSpec.parse(f"toy={toy_score_midi}@90")],
        n_performance=2,
        n_practice=0,
        renderer=make_renderer_factory(),
        sample_rate=16_000,
    )
    pairs = benchmark_pairs([bench.root])
    assert len(pairs) == 2
    data = ClipDataset(pairs, n_frames=100, n_items=4)
    feats, targets, _gain = data[0]
    assert feats.shape == (100, 229)
    assert targets["onset"].shape == (100, 88)
    assert torch.equal(data[0][0], feats)  # reproducible
    config = TrainConfig(
        steps=4,
        batch_size=2,
        clip_frames=100,
        eval_every=2,
        workers=0,
        val_seconds=5,
        model=ModelConfig(channels=4, hidden=16),
    )
    audio, _, gain = ClipDataset(pairs, n_frames=100, n_items=4, raw_audio=True)[0]
    assert gain == _gain
    from recordtime.transcribe.features_torch import log_mel_torch

    on_device = log_mel_torch(audio[None])[0, 10:110] + gain
    np.testing.assert_allclose(on_device.numpy(), (feats + gain).numpy(), atol=5e-4, rtol=1e-5)
    best = train(pairs[:1], pairs[1:], tmp_path / "run", config, device="cpu", log=lambda _: None)
    assert best.is_file()
    assert len((tmp_path / "run" / "history.jsonl").read_text().splitlines()) == 2
    # resuming continues at the saved step instead of starting over
    lines: list[str] = []
    longer = replace(config, steps=6)
    train(
        pairs[:1], pairs[1:], tmp_path / "run", longer, device="cpu", resume=True, log=lines.append
    )
    assert any("resuming at step 4" in line for line in lines)
    assert len((tmp_path / "run" / "history.jsonl").read_text().splitlines()) == 3
    from recordtime.transcribe.model import Transcriber

    model = Transcriber.load(torch.load(best, weights_only=False))
    threshold, scores = evaluate_files(model, pairs[1:], seconds=5)
    assert 0.0 <= scores.f1 <= 1.0
    assert 0.0 < threshold < 1.0


def test_loss_weights_rare_positives():
    """Regression: unweighted, predicting "no onset" everywhere was nearly optimal."""
    from recordtime.transcribe.model import loss

    targets = {h: torch.zeros(1, 100, 88) for h in ("onset", "frame", "offset", "velocity")}
    targets["onset"][0, 50, 40] = 1.0
    never = {h: torch.full((1, 100, 88), -6.0) for h in ("onset", "frame", "offset")}
    never["velocity"] = torch.zeros(1, 100, 88)
    hit = {h: v.clone() for h, v in never.items()}
    hit["onset"][0, 50, 40] = 6.0
    # getting the one onset right must matter, not vanish in the average
    assert loss(never, targets, 0)["onset"] > 5 * loss(hit, targets, 0)["onset"]


def test_make_tracker():
    from recordtime.transcribe.tracking import make_tracker

    assert make_tracker("none", "run", {}) is None
    with pytest.raises(ValueError, match="unknown tracker"):
        make_tracker("tensorboard", "run", {})


def test_resource_meter_on_cpu():
    from recordtime.transcribe.resources import ResourceMeter, describe

    meter = ResourceMeter(torch.device("cpu"))
    for _ in range(3):
        meter.waited()
        meter.stepped()
    usage = meter.sample()
    assert 0.0 <= usage["sys/data_wait_share"] <= 1.0
    assert usage["sys/cpus"] >= 1
    assert "data wait" in describe(usage)
