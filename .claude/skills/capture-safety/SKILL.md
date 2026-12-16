---
name: capture-safety
description: Use when recording, inspecting or validating Sentire captures, or when touching JACK or held-out data in interactive_ddsp.
---

# Capture safety

- Held-out takes `007`, `014`, `020` and `830737` stay unopened unless the
  user authorises them separately.
- Never play raw multichannel captures (e.g. `*_13ch.aiff`). Render mono
  derivatives instead.
- Do not start, stop or reconfigure shared JACK without explicit user
  authorisation.
- Capture only when the plan has passed independent high-level model review, and run
  validation on the isolated, hash-verified train/validation view.
- For forestPad, touch implies proximity 1 throughout the touch; proximity
  without touch is valid. Verify the coupling in recorded controls. If a
  requested trajectory conflicts, stop and report; do not alter it silently.
- Record sample rate, buffer size actually reported by the driver, and any
  warnings in the capture log (e.g. `Broken pipe` after `/quit`).
- Preserve historical controls without reframing them.
