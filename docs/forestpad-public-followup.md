# Public main follow-up list (c66e5bb)

Documentation-only. Nothing here was changed on public main. Evidence was
read with `git show` and `grep` only.

Status update (2026-12-16): items (a) and (b) are done locally on branch
`public/license-readme-20261216` (commit `7735615`), not pushed or
published. Items (c) and (d) remain open for the owner. Sections below keep
the original findings at `c66e5bb`; status lines mark what changed.

## (a) README claims alignment creates `audio.wav`

**Status: done locally, not pushed/published.** Commit `7735615` on
`public/license-readme-20261216` edits `README.md` (+7/-1) to list only
`aligned_controls.npz` and `alignment_manifest.json` and to tell users to copy
their mono 48 kHz PCM recording in as `audio.wav`. The original finding
follows.

- File and lines: `README.md:65-69` at `c66e5bb`, the list under "Each output
  directory contains:". Line 69 reads "`audio.wav` — mono 48kHz PCM audio".
- Evidence: `prepare_paired_take.py` is only a 57-line wrapper in the repo
  root (its help text at line 31 names the two outputs). The real writer is
  `engine_ddsp/paired_take.py`: `np.savez` at line 863 writes
  `aligned_controls.npz`, and line 871 writes the manifest JSON
  (`alignment_manifest.json`). The `wave` module is used only to read and
  validate the input header (`_inspect_audio_wav`, lines 481-495). No code
  path writes audio.
- Training reads `audio.wav` by default
  (`engine_ddsp/paired_data.py:256`, `manifest.get("audio", {}).get("path",
  "audio.wav")`), so users must supply it themselves.
- Proposed wording for lines 65-69:

  > Each output directory contains:
  > - `aligned_controls.npz` — control matrix and validity mask
  > - `alignment_manifest.json` — metadata and channel definitions
  >
  > The aligner does not write audio. Copy the matching mono 48 kHz PCM
  > recording into the directory as `audio.wav` before training.

- Related: `docs/COLLABORATOR_GUIDE.md` on `orch/forestpad-inventory-recovery`
  already documents this gap (its section 2 copies the WAV by hand).

## (b) No root LICENSE or COPYING

**Status: done locally, not pushed/published.** Commit `7735615` adds the
GNU GPL v3 text as `LICENSE` (owner decision 2026-12-16) and a README
"License" section stating that the vendored `third_party/polyddsp` keeps its
own MIT license (`third_party/polyddsp/LICENSE`). Before publication, a
lawyer or the owner should confirm that GPLv3 for the project is compatible
with the vendored MIT component and that the notice and copyright holder
are correct. The questions below are kept for that review, in particular
whether trained weights, recordings and documents need separate terms.

- `git ls-tree --name-only c66e5bb` shows no LICENSE or COPYING, and the
  README has no license text.
- Question for the owner (no license is chosen here): *Under what terms may
  others use, modify and redistribute this code, models and documentation,
  and does the answer differ for code, trained weights, recordings and
  documents?*
- Also needed from the owner: copyright holder name for the notice,
  third-party or institutional obligations, and whether any data or model
  files need separate terms.

## (c) Tracked graphify-out files: controlled review procedure

Tracked on public main: `graphify-out/graph.json` (about 1.6 MB),
`graphify-out/GRAPH_REPORT.md`, `cost.json`, `.cloud-cta-shown`. Both main
files contain lexical indicators in these categories: V9 labels, held-out
split terms, audio filenames, and answer or mapping terms. Aggregate
case-insensitive line counts for the first two categories only (V9 label
and held-out split-term patterns; no other class contributed): `graph.json`
1 line (it is probably a single long line, so the count understates
occurrences), `GRAPH_REPORT.md` 47 lines. The other categories have not been
counted.

Status: open. Counts at `c66e5bb` are counts only, with no matched strings
reproduced here: `graphify-out/graph.json` 1 line, `graphify-out/GRAPH_REPORT.md`
47 lines. Recommended: the owner reviews privately using the procedure below,
then regenerates `graphify-out` with protected paths excluded or untracks it
before publishing. No V9 keys or answers, and no held-out takes, were opened
for this note.

Procedure (aggregate counts only):

1. The reviewer works on a scratch copy and never opens V9 keys, answers or
   held-out takes. Held-out takes are not opened or played.
2. Per category, run `grep -c -o -i -E '<pattern>'` and record only the
   count per file. Do not print matching lines or context. Record the
   patterns in a private note, not in this repository.
3. Extract node and edge label fields, for example with `jq`. Output only
   counts of labels that match a category, never the labels.
4. Classify each category as (i) a name only, (ii) a path to protected
   material, or (iii) content derived from protected material. Record the
   class beside each count.
5. Owner decides: keep, regenerate with protected paths excluded, or
   untrack (`git rm --cached`, add to `.gitignore`). Untracking does not
   remove history, so a history rewrite is a separate owner decision.
6. After any change, repeat step 2 and confirm the counts fall to the
   target the owner set.

## (d) `docs/FORESTPAD_QUARANTINE_REPORT.md`: public vs protected

- Public file at `c66e5bb`: 52 lines. Content: quarantine outcome, evidence
  and limits, next validation, and a review and delegation log.
- Byte-identical to the public file (blob `bb23ae7`): the copies on
  `feature/forestpad-quarantine-test` and `orch/forestpad-inventory-recovery`.
- Already known to differ: the staged copy in the protected checkout's index
  is a different blob (`5ae2403`, from `git ls-files -s`; contents not
  opened). An earlier inventory measured it at +28/-36 lines versus public.
  Parity is not an open question.
- Update: the staged protected copy (`5ae2403`) has since been saved on branch
  `wip/forestpad-checkout-20261216` (commit `0b7e33b`). The owner must reconcile
  which version is authoritative. Recommendation: the public version
  (`bb23ae7`) stays, because it keeps the stronger limitations wording; the
  owner's variant is preserved on the wip branch and can be diffed or merged
  selectively.
- Owner action: reconcile which version is authoritative before anything is
  published, and update public main or the protected copy accordingly.
- Content risk to note: the log names agents, models and terminal labels,
  and the report states the quarantine is local and unmerged. That wording
  may be stale on public main.
- Material claims to keep prominent: quarantine is not evidence of nn.ar
  stability, and the full suite was not verified (12 collection errors).

## (e) `docs/COLLABORATOR_GUIDE.md` (from `orch/forestpad-inventory-recovery`)

Needs these before sharing:

- License: GPLv3 is now chosen locally (b), not yet published. Add a notice
  to the guide only once the license is published.
- Hostnames: line 146 and the following text warn that TensorBoard event
  filenames can embed the hostname. The guide's own advice is to strip them
  from shared copies. Apply that check to anything attached.
- Paths: the grep found no `/home`, user-name or `MEGA` strings. Re-run
  the grep after every edit, and also check for absolute paths in the output
  of any commands the guide asks collaborators to run.
- Commit reference: the guide is pinned to `c66e5bb` (line 12). The
  startup-error workaround there may be obsolete after later fixes. Confirm
  before sharing.
- The audio.wav claim is fixed in the local README commit (item a), not yet
  published; the guide and README then agree once it lands.
