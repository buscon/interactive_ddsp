# forestPad control semantics

The forestPad model takes `[f0_Hz, raw_proximity, touch_gate]`. Sentire derives
touch from raw proximity strictly greater than 0.98. Proximity need not equal 1
during touch and may be nonzero without touch.

In the verified Dataset_v7 recording path, channel 9 (gate) is the thresholded
channel 8 (raw sensor) delayed by 64 samples: `gate[64:] == (sensor[:-64] >
0.98)`. At 48 kHz this is 1.33 ms. Verify timing independently for other capture
paths, and preserve recorded controls unchanged. Channel 11 is mapped proximity,
a diagnostic, not the raw model input or the touch detector signal.

Some existing synthetic validators require mapped proximity to equal 1 during
touch. This is a fixture convention, not a rule for authentic recordings.

The earlier scratch capture at `/tmp/opencode/forestpad-sweep-run.Sa3u1cO4`
used touch with zero proximity. That gate-only condition does not represent the
Sentire threshold relationship; its observed decay is not evidence of generalized
model behaviour.
Paths under `/tmp/opencode` are local temporary artifacts, not durable records.
