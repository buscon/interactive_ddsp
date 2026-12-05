import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.forest.eval_forest_ddsp import evaluate_segment
from scripts.forest.train_forest_ddsp import (
    build_forest_model,
    compute_multiscale_loss,
    compute_recording_gains,
    create_new_run_dir,
    screen_training_segments,
    sound_id_mapping,
)


def _write_segment(root, filename, audio, split, rec, sensor=None):
    np.savez(
        root / filename,
        audio=np.asarray(audio, dtype=np.int16),
        sensor=np.asarray(sensor if sensor is not None else [0.2, 0.8], dtype=np.float32),
    )
    return {
        'filename': filename,
        'freesound_id': str(rec),
        'split': split,
        'filtered': False,
    }


def _manifest_file(path, segments):
    path.write_text(json.dumps({'segments': segments}))
    return str(path)


def _gain_config(**overrides):
    return {
        'enabled': True,
        'target_dbfs': -23.0,
        'max_gain_db': 35.5,
        **overrides,
    }


def test_active_manifest_crest_screening_and_gain_recalculation():
    manifest_path = Path('/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json')
    root = Path('/tmp/opencode/forest-ddsp-data/prepared')
    if not manifest_path.exists() or not root.exists():
        pytest.skip('Prepared forest manifest/dataset is unavailable')
    manifest = json.loads(manifest_path.read_text())
    excluded_30, records_30 = screen_training_segments(manifest, str(root), ['train'], 30.0)
    assert len(excluded_30) == 3
    gains_30 = compute_recording_gains(
        str(manifest_path), str(root), _gain_config(max_peak_dbfs=None), excluded_30
    )
    assert gains_30['822812']['peak_dbfs_after'] > 0.0
    assert gains_30['822812']['n_segments_retained'] == 3
    assert len(records_30) == 3

    excluded_26, records_26 = screen_training_segments(manifest, str(root), ['train'], 26.0)
    expected = {
        'train_822812_250.0.npz',
        'train_822812_260.0.npz',
        'train_830641_180.0.npz',
        'train_830641_280.0.npz',
    }
    assert excluded_26 == expected
    assert all(r['split'] == 'train' for r in records_26)
    gains_26 = compute_recording_gains(
        str(manifest_path), str(root), _gain_config(max_peak_dbfs=-1.0), excluded_26
    )
    assert len(gains_26) == 6
    for stats in gains_26.values():
        assert abs(stats['rms_dbfs_before'] + stats['gain_db'] + 23.0) <= 0.05
        assert stats['peak_dbfs_after'] <= -1.0 + 1e-8
        assert stats['clipped'] is False
    assert sum(v['n_segments_retained'] for k, v in gains_26.items() if v['split'] == 'train') == 18
    assert sum(v['n_segments_excluded'] for k, v in gains_26.items() if v['split'] == 'train') == 6


def test_v1_defaults_keep_clip_loss_and_no_normalization(tmp_path):
    audio = np.full(960, 2000, dtype=np.int16)
    segment = _write_segment(tmp_path, 'train.npy.npz', audio, 'train', 'a')
    manifest_path = _manifest_file(tmp_path / 'manifest.json', [segment])
    assert compute_recording_gains(manifest_path, str(tmp_path), {}) == {}
    manifest = json.loads(Path(manifest_path).read_text())
    excluded, _ = screen_training_segments(manifest, str(tmp_path), ['train'], None)
    assert not excluded
    torch.manual_seed(7)
    pred, target = torch.rand(1, 960), torch.rand(1, 960)
    implicit, _ = compute_multiscale_loss(pred, target, [256], 0.5)
    explicit, _ = compute_multiscale_loss(pred, target, [256], 0.5, rms_mode='clip')
    assert torch.equal(implicit, explicit)


def test_screening_is_train_only_and_gains_are_per_recording(tmp_path):
    constant = np.full(100, 1000, dtype=np.int16)
    impulse = np.zeros(100, dtype=np.int16)
    impulse[-1] = 20000
    segments = [
        _write_segment(tmp_path, 'train_clean.npz', constant, 'train', 'train-rec'),
        _write_segment(tmp_path, 'train_impulse.npz', impulse, 'train', 'train-rec'),
        _write_segment(tmp_path, 'val_impulse.npz', impulse, 'val', 'val-rec'),
        _write_segment(tmp_path, 'test_impulse.npz', impulse, 'test', 'test-rec'),
    ]
    manifest_path = _manifest_file(tmp_path / 'manifest.json', segments)
    manifest = json.loads(Path(manifest_path).read_text())
    excluded, detail = screen_training_segments(manifest, str(tmp_path), ['train'], 15.0)
    assert excluded == {'train_impulse.npz'}
    assert detail[0]['split'] == 'train'
    gains = compute_recording_gains(manifest_path, str(tmp_path), _gain_config(), excluded)
    assert gains['train-rec']['n_segments_retained'] == 1
    assert gains['val-rec']['n_segments_retained'] == 1
    assert gains['test-rec']['n_segments_retained'] == 1
    assert gains['val-rec']['gain_db'] == pytest.approx(gains['test-rec']['gain_db'])
    assert gains['train-rec']['gain_db'] != pytest.approx(gains['val-rec']['gain_db'])
    mapping = sound_id_mapping(manifest)
    assert mapping == {'train-rec': 0}
    assert mapping.get('val-rec', 0) == 0
    assert mapping.get('test-rec', 0) == 0


@pytest.mark.parametrize('rms_mode', ['frame_log', 'clip'])
def test_zero_rms_input_has_finite_gradients(rms_mode):
    pred = torch.zeros(1, 960, requires_grad=True)
    target = torch.zeros(1, 960)
    loss, _ = compute_multiscale_loss(pred, target, [256], 0.5, rms_mode=rms_mode)
    loss.backward()
    assert torch.isfinite(loss)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


class _FixedOutputModel:
    def __init__(self, output):
        self.output = output

    def __call__(self, **kwargs):
        return self.output.reshape(1, -1, 1)


def test_eval_uses_common_loss_and_unscales_normalized_model(tmp_path):
    n = 960
    t = np.arange(n, dtype=np.float32) / n
    raw_pred = (0.03 * np.sin(2 * np.pi * 11 * t)).astype(np.float32)
    raw_target = (0.025 * np.sin(2 * np.pi * 13 * t)).astype(np.float32)
    gain = 17.0
    audio_i16 = np.clip(raw_target * 32767, -32768, 32767).astype(np.int16)
    seg = _write_segment(tmp_path, 'segment.npz', audio_i16, 'test', 'unseen')
    config = {
        'data': {'root': str(tmp_path), 'sample_rate': 48000},
        'loss': {'scales': [256], 'overlap': 0.5, 'w_lin': 100.0, 'w_rms': 1.0, 'rms_mode': 'clip'},
    }
    gains = {'unseen': {'gain': gain}}
    mapping = {'known-train': 0}
    raw_metrics = evaluate_segment(
        _FixedOutputModel(torch.from_numpy(raw_pred)), seg, config, gains, mapping, 'cpu',
        normalized_model=False, eval_rms_mode='frame_log',
    )[2]
    normalized_metrics = evaluate_segment(
        _FixedOutputModel(torch.from_numpy(raw_pred * gain)), seg, config, gains, mapping, 'cpu',
        normalized_model=True, eval_rms_mode='frame_log',
    )[2]
    for key in (
        'rms_error_db', 'raw_rms_error_db', 'frobenius_spectral_convergence', 'loss', 'raw_loss'
    ):
        assert normalized_metrics[key] == pytest.approx(raw_metrics[key], abs=2e-5)
    assert normalized_metrics['raw_output_rms_dbfs'] == pytest.approx(raw_metrics['raw_output_rms_dbfs'], abs=1e-4)


def test_v2_noise_only_model_has_finite_gradients_on_all_bands():
    config = yaml.safe_load(Path('configs/forest_ddsp_v2_noise.yaml').read_text())
    model = build_forest_model(config)
    torch.manual_seed(21)
    sensor = torch.rand(1, 2, 1)
    touch = torch.rand(1, 2, 3)
    ids = torch.tensor([0])
    note = torch.zeros(1, 2, 1)
    pred = model(sensor=sensor, touch=touch, sound_id=ids, note=note).squeeze(-1)
    target = torch.rand_like(pred) * 0.05
    loss, _ = compute_multiscale_loss(pred, target, [256], 0.5, rms_mode='frame_log')
    loss.backward()
    grad = model.noise_head.bias.grad
    assert torch.isfinite(loss)
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.all(grad != 0)


def test_run_directory_creation_refuses_reuse_and_v1(tmp_path):
    created = create_new_run_dir(tmp_path, 'first-run')
    assert created.is_dir()
    with pytest.raises(FileExistsError):
        create_new_run_dir(tmp_path, 'first-run')
    with pytest.raises(FileExistsError):
        create_new_run_dir(tmp_path, 'forest_pilot_v1')
