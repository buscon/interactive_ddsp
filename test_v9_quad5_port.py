"""V9 quad5 port tests (Arm G envelope on Arm E): buffers, validation, forward math,
checkpoint migration, config wiring. Run: python3 test_v9_quad5_port.py"""
import math
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_ddsp.sensor_ddsp import SensorDDSP

device = "cuda" if torch.cuda.is_available() else "cpu"
F0 = [110.0, 210.0, 100.0, 110.0]
KW = dict(n_sounds=4, hidden_size=128, n_harmonic=32, n_bands=17,
          sampling_rate=48000, block_size=480, sound_emb_dim=8,
          attack_lag_s=[0.023, 0.026, 0.065, 0.025])
QUAD = dict(swarm_depth_buildup=5.0, swarm_depth_power=2.0, swarm_depth_min=0.003)


def make_model(seed=0, **kw):
    torch.manual_seed(seed)
    m = SensorDDSP(f0_base_hz=F0, **{**KW, **kw})
    return m.to(device).eval()


def make_inputs(T=1000, onset_frame=300):
    t = torch.zeros(1, T, 1, device=device)
    for i in range(onset_frame, T):
        t[0, i, 0] = math.log1p((i - onset_frame) * 0.01)
    t_sec = torch.expm1(t.clamp(min=0))
    touch = torch.cat([t, (t_sec > 0) * torch.exp(-t_sec / 0.5),
                       torch.clamp(t_sec, 0, 40)], dim=-1)
    return torch.ones(1, T, 1, device=device), touch


def f0_track(m, sound_id, sensor, touch):
    note = torch.zeros(1, sensor.shape[1], 1, device=device)
    with torch.no_grad():
        out = m(sensor, touch, torch.tensor([sound_id], device=device), note=note)
        assert not torch.isnan(out).any()
    return m._last_f0.detach().squeeze().cpu().numpy()


def window_amp(dev, t_sec, win=50):
    """peak-to-peak/2 of dev over the 0.5 s window starting at absolute time t_sec (s)."""
    import numpy as np
    dev = dev - float(np.median(dev))
    s = int(t_sec * 100)
    w = dev[s:s + win]
    return float((w.max() - w.min()) / 2)


# ---------------------------------------------------------------- 1. legacy ctor defaults + buffers
m = make_model()
assert m.swarm_mode.item() == 0, "swarm_mode 'legacy' must normalize to False"
assert float(m.swarm_depth_buildup.item()) == 0.0
assert float(m.swarm_depth_power.item()) == 1.0
assert float(m.swarm_depth_min.item()) == 0.0
print("[1] OK: ctor defaults are legacy (buildup=0.0, power=1.0, min=0.0, swarm_mode=False) -> old ckpts unmutated")

# ---------------------------------------------------------------- 2. validation
for bad, exc in [
    (dict(swarm_depth_power=0.0), "power"),
    (dict(swarm_depth_power=-1.0), "power"),
    (dict(swarm_depth_min=-0.1), "min"),
    (dict(swarm_depth_buildup=-1.0), "buildup"),
    (dict(swarm_mode="source", swarm_depth_buildup=5.0), "exclusive"),
    (dict(swarm_mode="bogus"), "swarm_mode"),
]:
    try:
        make_model(**bad)
        raise AssertionError(f"no error for {bad}")
    except ValueError as e:
        assert exc in str(e), (bad, str(e))
assert make_model(swarm_mode="source").swarm_mode.item() == 1  # allowed when buildup == 0
print("[2] OK: validation raises on power<=0, min<0, buildup<0, source+buildup, bad label")

# ---------------------------------------------------------------- 3. quad forward math
# touch onset at t=3.0 s; contact = t-3; u = clamp(contact/5, 0, 1);
# quad depth = 0.003 + 0.297 * u^2 (locked to [0.003, 0.300]). Window amp ~ envelope max
# inside the 0.5 s window, so compare against depth at window END (max u), tolerance for
# f0_head drift.
sensor, touch = make_inputs()
f0s = f0_track(make_model(seed=0, **QUAD), 2, sensor, touch)
dev = f0s / F0[2] - 1.0
for t_abs, u_end in [(3.5, 0.2), (5.5, 0.6), (7.5, 1.0), (8.5, 1.0)]:
    depth = 0.003 + 0.297 * u_end ** 2
    amp = window_amp(dev, t_abs)
    print(f"  t={t_abs}s contact={t_abs-3}s u_end={u_end:.2f} amp={amp:.4f} expected~<={depth:.4f}")
    assert abs(amp - depth) < 0.05, (t_abs, amp, depth)
amp_full = window_amp(dev, 8.5)  # u=1 throughout [8.5,9.0): depth constant 0.300
assert abs(amp_full - 0.300) < 0.04, amp_full
a_mid = window_amp(dev, 5.5)
assert a_mid < 0.12, f"not quadratic: {a_mid}"  # linear would give ~0.15+
a_on = window_amp(dev, 3.5)
assert 0.0 < a_on < 0.03, a_on  # floor 0.003..0.014 in first window, small but > 0
print("[3] OK: quad path — floor at onset, quadratic ramp, locks at 0.300")

# ---------------------------------------------------------------- 4. legacy linear path + non-swarm bit-identical
m_quad = make_model(seed=42, **QUAD)
m_lin = make_model(seed=42, swarm_depth_buildup=5.0,
                   swarm_depth_power=1.0, swarm_depth_min=0.0)  # Arm F linear
m_off = make_model(seed=42)  # buildup=0: ramp disabled (default)
for sid, name in [(0, "canopy"), (1, "forestPad"), (3, "moss")]:
    a = f0_track(m_quad, sid, sensor, touch)
    b = f0_track(m_off, sid, sensor, touch)
    d = float(abs(a - b).max())
    print(f"[4] {name}: quad5 vs buildup=0 max diff = {d:.3e}")
    assert d < 1e-6, name
f0l = f0_track(m_lin, 2, sensor, touch)
amp_lin = window_amp(f0l / F0[2] - 1.0, 5.5)
print(f"[4] linear path amp at window [5.5,6.0) (u 0.5->0.6): {amp_lin:.4f} (linear ~0.15-0.18)")
assert 0.12 < amp_lin < 0.20, amp_lin
print("[4] OK: non-swarm bit-identical; buildup=0 disables ramp; linear path = base*u")

# ---------------------------------------------------------------- 5. checkpoint migration
m_c = make_model(seed=7, **QUAD)
sd = m_c.state_dict()
# pre-quad5 checkpoint: no swarm_depth_*/swarm_mode, plus legacy Task-3 keys
sd_legacy = {k: v for k, v in sd.items()
             if k not in ("swarm_depth_buildup", "swarm_depth_power",
                          "swarm_depth_min", "swarm_mode")}
sd_legacy["swarm_delay_s"] = torch.tensor(2.0)
sd_legacy["swarm_ramp_s"] = torch.tensor(2.0)
m2 = make_model(seed=9)
m2.load_state_dict(sd_legacy, strict=True)  # must not raise (legacy keys dropped)
assert float(m2.swarm_depth_buildup.item()) == 0.0
assert float(m2.swarm_depth_power.item()) == 1.0
assert float(m2.swarm_depth_min.item()) == 0.0
assert m2.swarm_mode.item() == 0
# quad ckpt round-trips
m3 = make_model(seed=9)
m3.load_state_dict(sd, strict=True)
assert float(m3.swarm_depth_buildup.item()) == 5.0
assert float(m3.swarm_depth_power.item()) == 2.0
assert abs(float(m3.swarm_depth_min.item()) - 0.003) < 1e-7
print("[5] OK: pre-quad ckpt (with legacy Task-3 keys) loads strict=True -> 0.0/1.0/0.0; quad ckpt round-trips 5.0/2.0/0.003")

# ---------------------------------------------------------------- 6. config wiring
cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "config_sensor_v9_armE_shape.yaml")))
assert cfg["model"]["swarm_mode"] == "legacy"
assert cfg["model"]["swarm_depth_buildup"] == 5.0
assert cfg["model"]["swarm_depth_power"] == 2.0
assert cfg["model"]["swarm_depth_min"] == 0.003
mc = cfg["model"].copy()
for k in ("f0_base_hz_override", "lfo_rate_base", "lfo_depth_mul_base", "lfo_depth_add_base"):
    mc.pop(k, None)
mc["f0_base_hz"] = F0
for kw in ("swarm_mode", "swarm_depth_buildup", "swarm_depth_power", "swarm_depth_min"):
    if kw in cfg["model"]:
        val = cfg["model"][kw]
        if kw == "swarm_mode" and isinstance(val, str):
            val = val.strip().lower() in ("source", "true", "on", "1")
        mc[kw] = val
m4 = SensorDDSP(**mc)
assert m4.swarm_mode.item() == 0
assert float(m4.swarm_depth_buildup.item()) == 5.0
assert float(m4.swarm_depth_power.item()) == 2.0
assert abs(float(m4.swarm_depth_min.item()) - 0.003) < 1e-7
print("[6] OK: config_sensor_v9_armE_shape.yaml -> buffers 5.0/2.0/0.003, swarm_mode legacy")

# ---------------------------------------------------------------- 7. grads
m_g = make_model(seed=0, **QUAD)
m_g.train()
sensor_g, touch_g = make_inputs(T=200, onset_frame=50)
out = m_g(sensor_g, touch_g, torch.tensor([2], device=device),
          note=torch.zeros(1, 200, 1, device=device))
out.pow(2).mean().backward()
g = m_g.lfo_depth_mul_emb.weight.grad
assert g is not None and torch.isfinite(g).all()
print("[7] OK: forward/backward finite, grads flow")

print("\nALL QUAD5 PORT TESTS PASSED")
