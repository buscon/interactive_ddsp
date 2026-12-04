#!/usr/bin/env python3
"""Evaluate forest DDSP checkpoints on normalized recordings and save renders."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from engine_ddsp.sensor_ddsp import SensorDDSP
from engine_ddsp.synth import multiscale_fft
from scripts.forest.train_forest_ddsp import (
    compute_multiscale_loss, compute_recording_gains, sound_id_mapping,
)


def build_forest_model(config):
    mc = config.get('model', {}).copy()
    for key in ('sound_names', 'lfo_rate_base', 'lfo_depth_mul_base', 'lfo_depth_add_base'):
        mc.pop(key, None)
    f0 = mc.pop('f0_base_hz_override', None)
    if f0 is None:
        f0 = [110.] * mc.get('n_sounds', 6)
    attack = mc.pop('attack_lag_s', None)
    onset = mc.pop('onset_weighting', None)
    model = SensorDDSP(f0_base_hz=f0, **mc, onset_weighting=onset, attack_lag_s=None)
    n = model.n_sounds
    for name, values in (
        ('lfo_rate_base', config.get('model', {}).get('lfo_rate_base')),
        ('lfo_depth_mul_base', config.get('model', {}).get('lfo_depth_mul_base')),
        ('lfo_depth_add_base', config.get('model', {}).get('lfo_depth_add_base')),
        ('attack_lag_s', attack),
    ):
        if values is not None:
            values = list(values)
            values = (values + [values[-1]] * max(0, n - len(values)))[:n]
            model.register_buffer(name, torch.tensor(values, dtype=torch.float32))
    return model


def dbfs(rms):
    return float(20 * np.log10(max(float(rms), 1e-12)))


def spectral_convergence(pred, target, scales, overlap):
    p = multiscale_fft(pred, scales, overlap)
    t = multiscale_fft(target, scales, overlap)
    vals = []
    for ps, ts in zip(p, t):
        frames = min(ps.shape[-1], ts.shape[-1])
        ps, ts = ps[..., :frames], ts[..., :frames]
        vals.append(torch.norm(ps - ts, p='fro', dim=(-1, -2)) /
                    (torch.norm(ps, p='fro', dim=(-1, -2)) +
                     torch.norm(ts, p='fro', dim=(-1, -2)) + 1e-8))
    return float(torch.stack(vals).mean().item())


def input_tensors(segment, data_root, gains, id_mapping, device):
    d = np.load(Path(data_root) / segment['filename'], allow_pickle=True)
    target = d['audio'].astype(np.float32) / 32767.
    gain = gains.get(segment['freesound_id'], {}).get('gain', 1.)
    target *= gain
    sensor = d['sensor'].astype(np.float32)
    scaled = sensor * 30.
    touch = np.stack((np.log1p(scaled), np.exp(-scaled / .5), np.clip(scaled, 0, 40)), -1)
    note = np.zeros_like(sensor)
    raw_target = d['audio'].astype(np.float32) / 32767.
    return (
        target, raw_target, torch.from_numpy(sensor.reshape(1, -1, 1)).to(device),
        torch.from_numpy(touch[None]).to(device),
        torch.tensor([id_mapping.get(segment['freesound_id'], 0)], dtype=torch.long, device=device),
        torch.from_numpy(note.reshape(1, -1, 1)).to(device), gain,
    )


def write_float_wav(path, rate, audio):
    wavfile.write(str(path), rate, np.asarray(audio, dtype=np.float32))


def evaluate_segment(model, seg, config, gains, id_mapping, device, normalized_model):
    data = config['data']
    target, raw_target, sensor, touch, sound_id, note, gain = input_tensors(
        seg, data['root'], gains, id_mapping, device
    )
    with torch.no_grad():
        pred = model(sensor=sensor, touch=touch, sound_id=sound_id, note=note).squeeze(-1)
    n = min(pred.shape[-1], len(target))
    raw_pred = pred[..., :n]
    normalized_pred = raw_pred if normalized_model else raw_pred * gain
    target_t = torch.from_numpy(target[:n]).unsqueeze(0).to(device)
    norm_loss, parts = compute_multiscale_loss(
        normalized_pred, target_t, config.get('loss', {}).get('scales', [4096, 2048, 1024, 512, 256, 128]),
        config.get('loss', {}).get('overlap', .75), config.get('loss', {}).get('w_lin', 100.),
        config.get('loss', {}).get('w_rms', 1.), config.get('loss', {}).get('rms_mode', 'clip')
    )
    raw_target_t = torch.from_numpy(raw_target[:n]).unsqueeze(0).to(device)
    raw_loss, raw_parts = compute_multiscale_loss(
        raw_pred, raw_target_t, config.get('loss', {}).get('scales', [4096, 2048, 1024, 512, 256, 128]),
        config.get('loss', {}).get('overlap', .75), config.get('loss', {}).get('w_lin', 100.),
        config.get('loss', {}).get('w_rms', 1.), config.get('loss', {}).get('rms_mode', 'clip')
    )
    p_np = normalized_pred.squeeze(0).cpu().numpy()
    t_np = target[:n]
    per = {
        'filename': seg['filename'], 'recording': seg['freesound_id'],
        'sound_id': int(sound_id.item()), 'loss': float(norm_loss.item()),
        'loss_components': {k: float(parts[k]) for k in ('spectral_linear', 'spectral_log', 'rms')},
        'raw_loss': float(raw_loss.item()),
        'raw_loss_components': {k: float(raw_parts[k]) for k in ('spectral_linear', 'spectral_log', 'rms')},
        'frobenius_spectral_convergence': spectral_convergence(normalized_pred, target_t,
            config.get('loss', {}).get('scales', [4096, 2048, 1024, 512, 256, 128]),
            config.get('loss', {}).get('overlap', .75)),
        'output_rms_dbfs': dbfs(np.sqrt(np.mean(p_np ** 2))),
        'target_rms_dbfs': dbfs(np.sqrt(np.mean(t_np ** 2))),
        'rms_error_db': dbfs(np.sqrt(np.mean(p_np ** 2))) - dbfs(np.sqrt(np.mean(t_np ** 2))),
        'raw_output_rms_dbfs': dbfs(np.sqrt(np.mean(raw_pred.squeeze(0).cpu().numpy() ** 2))),
        'raw_target_rms_dbfs': dbfs(np.sqrt(np.mean(raw_target[:n] ** 2))),
        'raw_rms_error_db': (
            dbfs(np.sqrt(np.mean(raw_pred.squeeze(0).cpu().numpy() ** 2))) -
            dbfs(np.sqrt(np.mean(raw_target[:n] ** 2)))
        ),
        'max_abs_pred': float(np.max(np.abs(p_np), initial=0)),
        'nan': bool(np.isnan(p_np).any()),
    }
    return target[:n], p_np, per


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--output-dir', default=None, help='Exact eval_<tag> directory (smoke/testing)')
    parser.add_argument('--output-root', default=None)
    parser.add_argument('--tag', default=None)
    parser.add_argument('--norm-from', default='self', help="self or run directory containing gains.json")
    parser.add_argument('--max-segments', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0, help='Fixed synthesis noise seed')
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    run_name = args.run_name or checkpoint.parent.parent.name
    tag = args.tag or datetime.now().strftime('%Y%m%d_%H%M%S')
    output_root = Path(args.output_root or config.get('output', {}).get('root', '/tmp/opencode/forest-ddsp-training'))
    out = Path(args.output_dir) if args.output_dir else output_root / run_name / f'eval_{tag}'
    if out.name == 'forest_pilot_v1' or out.resolve() == output_root.resolve() / 'forest_pilot_v1':
        raise SystemExit('Refusing to write directly into forest_pilot_v1; choose a fresh eval_<tag> folder.')
    out.mkdir(parents=True, exist_ok=False)
    render_dir = out / 'renders'
    render_dir.mkdir()
    data = config['data']
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    manifest_path = data.get('manifest', '/tmp/opencode/forest-ddsp-data/forest_manifest_prepared.json')
    normalize_cfg = data.get('normalize', {})
    gains = compute_recording_gains(manifest_path, data['root'], {**normalize_cfg, 'enabled': True})
    if args.norm_from != 'self':
        gains_file = Path(args.norm_from) / 'gains.json'
        if not gains_file.exists():
            raise SystemExit(f'--norm-from gains file not found: {gains_file}')
        stored = json.loads(gains_file.read_text())
        for rec in gains:
            if rec in stored:
                gain_db = float(stored[rec]['gain_db'])
                gains[rec]['gain'] = 10 ** (gain_db / 20)
                gains[rec]['gain_db'] = gain_db
    manifest = json.loads(Path(manifest_path).read_text())
    mapping = sound_id_mapping(manifest)
    model = build_forest_model(config)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    normalized_model = bool(normalize_cfg.get('enabled', False))
    records = {}
    for split in ('val', 'test'):
        segs = [s for s in manifest['segments'] if s.get('split') == split and not s.get('filtered', False)]
        if args.max_segments is not None:
            segs = segs[:args.max_segments]
        results = []
        for seg in segs:
            original, rendered, metrics = evaluate_segment(
                model, seg, config, gains, mapping, device, normalized_model
            )
            results.append(metrics)
            rec = seg['freesound_id']
            start = seg.get('start_s', seg.get('start', seg.get('segment_index', 0)))
            stem = f"{split}_{rec}_{start}"
            write_float_wav(render_dir / f'{stem}_original.wav', data.get('sample_rate', 48000), original)
            write_float_wav(render_dir / f'{stem}_rendered.wav', data.get('sample_rate', 48000), rendered)
        numeric_keys = ('loss', 'raw_loss', 'frobenius_spectral_convergence', 'output_rms_dbfs',
                        'target_rms_dbfs', 'rms_error_db', 'raw_output_rms_dbfs',
                        'raw_target_rms_dbfs', 'raw_rms_error_db', 'max_abs_pred')
        agg = {k: float(np.mean([m[k] for m in results])) if results else float('nan') for k in numeric_keys}
        component_names = ('spectral_linear', 'spectral_log', 'rms')
        agg['loss_components'] = {
            k: float(np.mean([m['loss_components'][k] for m in results])) if results else float('nan')
            for k in component_names
        }
        agg['raw_loss_components'] = {
            k: float(np.mean([m['raw_loss_components'][k] for m in results])) if results else float('nan')
            for k in component_names
        }
        agg['n_segments'] = len(results)
        agg['sound_ids'] = sorted({m['sound_id'] for m in results})
        agg['nan_segments'] = sum(m['nan'] for m in results)
        agg['per_segment'] = results
        records[split] = agg
        print(f"{split}: {agg}")
    result = {
        'checkpoint': str(checkpoint), 'config': str(config_path), 'run_name': run_name,
        'norm_from': args.norm_from, 'normalized_model': normalized_model, 'splits': records,
        'gains': {rec: {k: v for k, v in info.items() if k != 'gain'} for rec, info in gains.items()},
    }
    (out / 'eval_results.json').write_text(json.dumps(result, indent=2))
    summary = ['Forest DDSP evaluation', f'Checkpoint: {checkpoint}', f'Normalized model: {normalized_model}']
    for split, agg in records.items():
        summary.append(f"{split}: n={agg['n_segments']} loss={agg['loss']:.6g} raw_loss={agg['raw_loss']:.6g} "
                       f"SC={agg['frobenius_spectral_convergence']:.6g} "
                       f"RMS error={agg['rms_error_db']:.3f} dB sound_ids={agg['sound_ids']}")
    (out / 'EVAL_SUMMARY.txt').write_text('\n'.join(summary) + '\n')
    print(f"Results: {out}")


if __name__ == '__main__':
    main()
