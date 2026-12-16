# Public main follow-up list (c66e5bb)

Documentation-only. Nothing here was changed on public main. Evidence was
read with `git show` and `grep` only.

## (a) README claims alignment creates `audio.wav`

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
- Owner action: reconcile which version is authoritative before anything is
  published, and update public main or the protected copy accordingly.
- Content risk to note: the log names agents, models and terminal labels,
  and the report states the quarantine is local and unmerged. That wording
  may be stale on public main.
- Material claims to keep prominent: quarantine is not evidence of nn.ar
  stability, and the full suite was not verified (12 collection errors).

## (e) `docs/COLLABORATOR_GUIDE.md` (from `orch/forestpad-inventory-recovery`)

Needs these before sharing:

- License: it inherits the open question in (b). Add a notice only once the
  owner decides.
- Hostnames: line 146 and the following text warn that TensorBoard event
  filenames can embed the hostname. The guide's own advice is to strip them
  from shared copies. Apply that check to anything attached.
- Paths: the grep found no `/home`, user-name or `MEGA` strings. Re-run
  the grep after every edit, and also check for absolute paths in the output
  of any commands the guide asks collaborators to run.
- Commit reference: the guide is pinned to `c66e5bb` (line 12). The
  startup-error workaround there may be obsolete after later fixes. Confirm
  before sharing.
- Fix the audio.wav claim at the source (item a) so the guide and README
  agree.
