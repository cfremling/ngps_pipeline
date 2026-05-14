# NGPS_Pypeit — Capabilities & State

Single source of truth for what this project must deliver, what is
implemented, and what is still pending. Read at the start of every
work session so you have a complete picture without re-litigating
prior decisions. Update in place when the user adds requirements or
changes direction.

## North star

Replace the MATLAB NGPS quicklook DRP with a PypeIt-driven pipeline
plus a Rust + Tauri GUI for diagnostics and manual interventions, in
two modes:

  - **Whole-night mode**: pull a night's raw data once, reduce
    everything, produce per-target merged 4-channel 1D spectra ready
    for Fritz.
  - **Live mode**: poll the observer host with rsync as raw files
    appear, fire the incremental pipeline on each new file, refresh
    the GUI in near-real-time.

Both modes share the same per-frame entry point. The system must be
able to start from an empty db with just one night's .fits data and
reproduce everything.

## Frozen architectural rules

These are not negotiable; they were learned at cost.

1. **No NGPS code in `pypeit/scripts/`.** All NGPS-specific logic
   lives either inside `pypeit/spectrographs/p200_ngps.py` (the
   instrument plugin) or in this external `ngps_pipeline/` package.
   Other PypeIt instruments do not ship advanced capabilities under
   `pypeit/scripts/`; neither does NGPS.
2. **No relative paths.** Everything is driven by an absolute-path
   TOML config (`ngps_pipeline.toml` -> `~/.config/ngps_pipeline.toml`
   -> `$NGPS_PIPELINE_CONFIG`), discovered at module load.
3. **No external CALSPEC dependency.** The std-truth spectrum is
   read from `SENS_STD_MODEL_FLAM` inside the pypeit `sens_*.fits`.
4. **Consistent column naming across SQL tables.** `pa_deg` is the
   slit position angle everywhere; `cassangle_deg` and
   `slit_angle_deg` are aliases that must NOT appear in the schema.
5. **Targets table = stable cross-night metadata only.** No
   observation-specific fields (no pa_deg, airmass, slit width, etc.)
   on the targets row.
6. **Channels are NOT independent.** Per-target SPAT[ch] is
   constrained to `std_spat[ch] + AD[ch] + acquisition_offset` where
   `acquisition_offset` is a single value shared across all four
   channels. The slicer sees the same light into all four arms; only
   atmospheric dispersion separates them.
7. **Central slit only.** The image slicer produces 3 slices per
   channel; only the central slice carries science. Never detect or
   extract on side slits. Forced extractions at the night-median
   predicted SPAT use the std star's central-slit profile + trace
   shape.
8. **OPT extraction, never BOX.** Manual or forced re-extractions use
   pypeit's `extract_optimal` API directly, with the std star's 2D
   profile (or the night-averaged profile) as the spatial profile.
9. **Use the pypeit API for re-extraction, not `run_pypeit`.**
   Re-running pypeit just to extract one frame was the cause of std
   spec1d corruption; do not do it again.
10. **2D coadd is the default coadd mode.** 1D coadd is also produced
    for comparison, but 2D is essential for faint traces where
    per-frame bspline overfits noise. Both products are kept; 2D is
    the canonical input to Fritz uploads.
11. **No em-dashes in writing for this user.**
12. **NGPS has no Xe lamp.** ThAr and FeAr only. The "Xe" entry in
    `NGPS Technical Specifications.docx` is wrong.
13. **NGPS flexure compensation is open-loop / model-driven** (Cass
    angle + pointing -> lookup table feed-forward), not closed-loop
    arc-line feedback. Do not propagate the DDD's closed-loop
    framing.
14. **Performance is a first-class constraint.** Every function that
    touches real data must be highly optimized:
    - 4-channel work always runs in parallel (rayon on the Rust
      side, `multiprocessing` on the Python side).
    - Numerical hot paths use BLAS / LAPACK via Apple's Accelerate
      framework (Rust: `ndarray-linalg` with the `accelerate`
      feature; SIMD via `std::simd` or `wide` where it pays).
    - GPU usage is allowed for image ops (Metal / wgpu for spec2d
      rendering and any 2D heavy-lift).
    - Target: in-memory operations on a 2k x 2k frame complete in
      single-digit milliseconds. Disk I/O obviously dominates the
      first read; everything after that is in-process.

## User-stated capability requirements

### Pipeline (whole night)
- One execution of `reduce.py <night>` produces all merged 4-channel
  1D + 2D spectra for the night.
- Frame consistency check drops cosmic-ray-contaminated frames
  (per-second continuum rate > 2.5x median).
- Pass D: cross-target outlier detection on the night's SPATs to flag
  mis-extractions.
- Pass E: manual re-extraction at night-median predicted SPAT, using
  the std star's (or night-averaged) 2D profile.
- Wavelength clipping at Fritz endpoints (~3200 to ~10000 A) on the
  final merged spec1d.
- Post-processing parallelism uses all available cores (4 cores
  reserved for the per-channel inner loop).
- Sensitivity functions: NO polynomial fitting. Settings already
  optimized (R=4000, telluric/sensfunc patched defaults).

### Live mode
- rsync source: `observer@ngps:/data/<night>/` (Palomar SSH tunnel
  via `source ~/palvnc.sh`).
- `--partial-dir=.rsync-partial` so partially-transferred files don't
  trigger pipeline.
- Default poll interval 30 s.
- Each new file fires `reduce.py` without `--force`; pypeit's
  calibration cache + spec1d-skip-if-exists makes this incremental
  (~30-60 s per new science exposure on this hardware).
- Pre-built cals applied to each .fits as it arrives.
- Coadds re-fired when N frames of the same target are present.
- Same code paths as whole-night mode.

### GUI (Rust + Tauri)
- Sub-1-second OPT re-extraction (rules out Python in the hot path).
- Native Rust extraction code reading on-disk spec2d directly.
- SQLite database with full setup metadata: night, target, frame,
  channel, slit, binspat, binspec, pa_deg, airmass, ra_deg, dec_deg,
  slit_width_arcsec, exptime, etc.
- Click on spec2d -> set SPAT -> drag to define local background ->
  "Re-extract" -> new 1D in <1 s.
- Local background fit for host-galaxy light removal.
- Sensfunc selection from db catalog (any night, any target).
- Fritz upload trigger.
- Manual frame rejection / inclusion override.
- Telluric correction toggle + per-target override.
- Diagnostic visualization: wavelength solution, flats, object
  finding, trace finding, all four channels' spec2d side-by-side.
- 4-channel spec2d display + 1D merged + Fritz overlay panel per
  target.
- Live + whole-night both supported; always startable from empty db.

### MATLAB .mlapp reference
- The MATLAB `.mlapp` at https://github.com/cfremling/NGPS_ql scopes
  the required interactive parts: night browser, target list, 1D and
  2D viewers, and the basic re-extraction interaction. Treat it as
  the visual / UX reference for what panels exist and what controls
  the user expects.
- We diverge in one important way: we do **real OPT re-extraction**
  via pypeit's `extract_optimal` API. The .mlapp does box extraction.
  Do not import that limitation.

## Phase plan + current state

### Phase 0 - read-only Rust scaffold + Python plumbing  [DONE]
- TOML config loader (`ngps_gui/src/config.rs`).
- DB read queries (`ngps_gui/src/db.rs`): list nights, targets,
  extractions.
- OneSpec FITS reader (`ngps_gui/src/fits.rs`) with pypeit zero-pad
  drop + sort.
- `ngps-cli` text-mode binary (`ngps_gui/src/bin/cli.rs`): nights,
  targets, extractions, show1d.
- Migration SQL `0001_initial.sql` with all required tables and
  consistent column naming.
- Migration SQL `0002_live_mode.sql` adds `frames.status`,
  `processed_at`, `failed_reason`, and the single-row `live_state`
  table.
- Python DB importer (`ngps_pipeline/db.py`) walks `work/` and
  populates the SQLite db. Verified on 20260501: 11 targets, 64
  frames, 4 sensfuncs, 44 extractions, 20 merged.
- Python live listener (`ngps_pipeline/live.py`) with `--watch` and
  `--pull-once` modes; CLI verified.

### Phase 1 - diagnostic UI  [READ-ONLY DONE 2026-05-10]
- Tauri 2.0 webview shell + plain HTML/CSS/JS frontend (no npm
  framework yet; uPlot/Svelte deferred until interactive Phase 2).
- Workspace layout: `ngps_gui` lib + cli (`ngps-cli`) + `src-tauri`
  Tauri shell binary (`ngps-gui`).
- Night browser (left rail) + target list (middle rail) + detail
  pane (right) with 1D plot, 4-channel spec2d strip, and per-channel
  extractions table.
- 1D viewer: canvas-based, autoscale via 1-99% percentile, hover
  shows wavelength + flux + mask state, switches between 1d-coadd
  and 2d-coadd merged outputs.
- 4-channel spec2d strip: stacked horizontal panels (u/g/r/i),
  asinh stretch (0.5-99.5%), block-mean downsample to 1100 px max,
  PNG + base64 sent over Tauri JSON, all four channels loaded in
  parallel via `rayon`.
- Live monitor toggle in the header: green pulsing dot + status
  text + Start/Stop button. `start_live_monitor` spawns
  `python -m ngps_pipeline.live <night> --watch` (subprocess);
  `stop_live_monitor` sends SIGINT so live.py can update the
  live_state row to is_running=0 before exit. Polls `live_state`
  every 5 s.
- Cli `ngps-cli` extended with `show2d <spec2d.fits>` for headless
  spec2d preview verification (used to validate HDU naming +
  asinh + percentile pipeline before wiring the GUI).
- Build: `brew install rust node cfitsio` + `cargo build -p ngps_app`
  produces `target/debug/ngps-gui`. Release build with LTO is
  available via `cargo build --release -p ngps_app`.

### Phase 2 - manual override + re-extract  [STARTED 2026-05-10]
Done so far:
- In-process Rust OPT extraction in `ngps_gui::extract`. Reads
  sciimg, ivarmodel, waveimg, bpmmask at full resolution; no Python
  shell-out for the hot path.
- Two profile modes:
  - Gaussian (caller supplies FWHM, default 5 px) -- the fallback
    when no std star is registered for the channel.
  - Std-derived master profile -- median-collapsed from the std's
    spec2d window across all bright spectral rows, then reprojected
    onto the target's clicked SPAT. The user's "use the std's
    exact 2D profile" requirement.
- Per-spectral-pixel parallel reduction via `rayon`.
- AppState caches loaded `Spec2DArrays` by path so subsequent clicks
  on the same target/channel skip the FITS read entirely.
- Click-to-set SPAT in the GUI: click any row of the 4-channel
  spec2d strip -> SPAT computed from x-coordinate -> re-extracted
  spectrum replaces the 1D plot -> red marker line drawn at clicked
  SPAT.
- `std_for_channel(night, channel)` Tauri command: returns
  `{std_target_id, std_spec2d_path, std_spat}` derived from the
  latest std-target extraction in the db. Pre-fetched on night
  select (all 4 channels in parallel) so click-to-extract goes
  straight into the master-profile path.
- Verified end-to-end via cli on real 20260501 data:
  - load_std=6.1 ms, build_master=18.9 ms, load_science=8.7 ms,
    extract=0.6 ms, total wall=35.0 ms (cold; cached subsequent
    clicks ~10 ms). Far below the 1 s target.

Still TODO:
- Save manual extraction back to db: insert MANUAL row into
  extractions + override_log entry. Spec1d FITS write + re-merge
  is a separate follow-up (call into Python finalize via subprocess
  rather than re-implementing the merge in Rust).
- Local-background fit (host galaxy removal): add UI for selecting
  bkg-region offsets, polynomial fit per spec row, subtract before
  OPT.
- Manual frame reject / include override surfaced in GUI.
- Telluric correction toggle + override per target.
- Sensfunc selector: pick any sensfunc in the db, re-flux this
  target with it. Apply sensfunc to the live re-extraction so the
  re-extracted spectrum is in flam (same scale as the merged plot)
  for direct comparison.
- Optimisations: cache the master profile alongside the
  `Spec2DArrays` to skip the median-collapse on subsequent clicks.
- Use Apple Accelerate via ndarray-linalg for the eventual
  local-bkg polynomial solve and master-profile shape fit (the
  current OPT inner loop is already 0.6 ms with rayon-only and
  doesn't need BLAS).

Done since the previous TODO list:
- Cross-channel SPAT propagation: when user clicks one channel, the
  marker lines on the other three channels are placed via the AD
  model (`SPAT[ch] = clicked + (target_AD[ch] - target_AD[clicked])`)
  using `target_AD` from the extractions table. User can confirm
  any of the projected SPATs by clicking that channel. The
  `cross_channel_inputs(night, target)` Tauri command bundles std
  + target AD + spec2d_path per channel.
- pypeit's recorded picked_spat is drawn as a faint gray dashed
  line on each spec2d row, alongside the user's red solid click
  marker, so it's obvious where pypeit landed vs where the user
  is reaching.
- Layout rewrite mirroring the matlab .mlapp: compact topbar
  (night selector + live monitor), left sidebar (action buttons +
  per-target metadata in a single-column key/value strip), top
  row split between 4-channel spec2d strip / spatial-profile
  canvas / target+frame tree, bottom row full-width 1D plot
  colour-coded by channel wavelength range.
- Spec2D view modes wired end to end: sky-sub (SCIIMG),
  raw (SCIIMG + SKYMODEL), obj-sub (SCIIMG - OBJMODEL). Radios in
  the spec2d header now trigger a reload through
  `load_spec2d_for_target(..., view_mode)`.
- Spec2D auto-zoom: backend computes an `active_{spat,spec}_{lo,hi}`
  range using a median+MAD threshold along each axis and ships it
  in `Spec2DPreview`. Frontend uses these as the default viewport
  so the dark detector edges around the slit-bearing strip never
  show up by default.
- Spec2D interactive zoom: per-canvas viewport state +
  click-drag rubber band zoom + scroll-wheel zoom anchored at
  the cursor + double-click to reset + global "Reset zoom"
  button. "Lock zoom" checkbox propagates viewport changes to the
  other three channels (matched on per-channel slit width).
- Spatial profile axis fixed: y-range now spans the 1-99% data
  percentile across all four channels with non-finite values
  skipped; previously the plot ran 0 to max(yHi) which hid
  detail when the baseline was non-zero.
- Frame-by-frame navigation: target tree shows every sequence
  number under each target; click a seq to load that specific
  frame's 4 channels, or click "stack" to revert.
- 2D-coadd race fix in `finalize.py`: pre-create the
  `QA_coadd/PNGs` directory + serialise the
  `pypeit_coadd_2dspec` subprocess invocations behind a
  threading.Lock. The race in pypeit's coadd2d output_paths()
  (`Path.mkdir(parents=True)` without `exist_ok=True`) was
  randomly losing whichever channel got there first; on the
  20260501 night that was the I channel for every science target.
- `--coadd-mode` default in `reduce.py` is now `1d` (skip the
  2D branch). The 2D coadd path remains opt-in via
  `--coadd-mode both`, and is now race-safe; default is "1d"
  until the user has re-run finalize with the fix and confirms
  the 2D outputs.

### Phase 3 - pipeline driver  [NOT STARTED]
- "Run reduce.py" / "Re-run finalize" buttons that subprocess-drive
  the Python pipeline headless and stream logs into the UI.
- Sensfunc selector: pick any sensfunc in the db, re-flux this
  target with it.
- Fritz upload trigger button (uses `.env` Fritz token).

### Pipeline (Python side)  [MOSTLY DONE]
- `ngps_pipeline.reduce` orchestrates the per-night flow.
- `ngps_pipeline.finalize` (formerly `p200_ngps_tellcor`) does
  flux-cal, merge, telcor, coadd, Pass D, Pass E.
- `ngps_pipeline.trace_predict` exposes the AD model and the
  constrained-pick logic.
- `ngps_pipeline.config` provides TOML-driven absolute paths and
  pypeit CLI resolution via `sys.executable` sibling.
- Migrations applied; db schema_version = 2.
- Clean post-config rerun verified 2026-05-09: 11 merged 1D + 10
  merged 2D outputs, exit 0.

### Open / not yet started
- Side-slit findobj/extract suppression in `run_pypeit` (CPU
  optimization; only central slit needed).
- Manual extraction at std trace shape for the "no central-slit
  detection at all" case (vs the Pass E "weak detection" case).
- Cal management refactor: pre-build cals once, cache, reuse for
  live mode (currently each `reduce.py` invocation re-checks cals).
- Auto-import to db after pipeline run completes (currently a manual
  `python -m ngps_pipeline.db import <night>` step).

### Cleared (no longer in scope this round)
- Fritz upload integration. Surface as a button in Phase 3 if and
  when the rest of the GUI is solid; not a blocker for read-only or
  interactive milestones.
- Restoring trace-prediction integration into the old tellcor module.
  The constrained pick + Pass D/E in `finalize.py` already cover
  this; focus is now exclusively on the GUI and its modes.

## File map

```
NGPS_Pypeit/
|-- ngps_pipeline.toml             # absolute-path config
|-- ngps_pipeline/
|   |-- __init__.py
|   |-- config.py                  # TOML + pypeit_cli() + python_cli()
|   |-- reduce.py                  # whole-night entry point
|   |-- finalize.py                # fluxcal, merge, coadd, Pass D/E
|   |-- trace_predict.py           # AD model + constrained_pick
|   |-- db.py                      # walk work/ -> populate SQLite
|   |-- live.py                    # rsync poll + incremental pipeline
|   |-- CAPABILITIES.md            # this document
|   `-- ngps_gui/                  # Rust + Tauri GUI
|       |-- Cargo.toml
|       |-- DESIGN.md
|       |-- README.md
|       |-- migrations/
|       |   |-- 0001_initial.sql
|       |   `-- 0002_live_mode.sql
|       `-- src/
|           |-- lib.rs
|           |-- config.rs
|           |-- db.rs
|           |-- fits.rs
|           `-- bin/cli.rs
`-- work/                          # work_dir from config
    |-- ngps_db.sqlite
    `-- <YYYYMMDD>/
        |-- raw/                   # rsynced from observer@ngps
        |-- pypeit_*/              # per-channel pypeit work dirs
        |-- merged/                # 1D-coadd merged onespec
        |-- merged_2d/             # 2D-coadd merged onespec (canonical)
        `-- logs/
```

## Memory cross-references

Persistent memory at
`~/.claude/projects/-Users-cfremling-Projects-NGPS/memory/` records
some of these constraints in standalone files for retrieval across
sessions:

- `ngps_channels_share_acquisition.md` - cross-channel constraint
- `ngps_extraction_central_slit_only.md` - central slit only
- `ngps_pypeit_test_target.md` - 20260501 + Fritz comparison
- `ngps_pypeit_phase2_status.md` - pypeit pipeline phase 2 state
- `ngps_extname_dispatch.md` - raw FITS HDU order is random
- `ngps_data_access.md` - db + raw FITS access workflow
- `palomar_ssh_tunnel.md` - palvnc.sh prerequisite
- `feedback_validate_snr_with_reference.md` - SNR sanity-check rule
- `no_emdashes.md` - no em-dashes
