#!/usr/bin/env python3
"""
NGPS night-reduction wrapper -- single command, fully non-interactive.

Usage (run from NGPS_Pypeit/):
    python ngps_pipeline/reduce.py 20260501

For each of the four NGPS channels (u, g, r, i) the wrapper runs:

  1. ``pypeit_setup -c C``  -- enumerate the science configuration.
  2. ``run_pypeit``         -- bias / flat / wave-cal / sky-sub / extract.
  3. ``pypeit_sensfunc``    -- build a sensitivity function from the
                               standard-star spec1d.
  4. ``pypeit_flux_calib``  -- apply the per-channel sensfunc to all
                               science spec1d files in that channel.
  5. ``ngps_pipeline.finalize`` -- central-slit trace
                               selection (closest to std SPAT, with
                               atmospheric-dispersion fallback),
                               per-channel coadd, per-channel empirical
                               airmass-scaled telluric correction
                               (std / CALSPEC, Beer-Lambert on airmass
                               ratio), and inverse-variance weighted
                               multi-channel merge.

The final per-target merged 1D spectrum lands in
``work/<DATE>/merged/<TARGET>.fits``; per-channel intermediate coadds
and telluric-corrected files live in ``work/<DATE>/merged_per_channel/``.

The script is fully non-interactive (zero prompts, zero clicks).
Existing outputs are reused unless ``--force`` is given.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

CHANNELS = ('r', 'g', 'i', 'u')
STANDARDS = ('Feige34', 'Feige110', 'BD+28', 'BD+25', 'BD+33', 'G191B2B', 'G191', 'HZ44')

# When invoked as ``python ngps_pipeline/reduce.py``, the script's
# own directory ends up on sys.path[0] but the parent (where the
# ``ngps_pipeline`` package lives) does not.  Bootstrap that here
# so both ``python ngps_pipeline/reduce.py`` and
# ``python -m ngps_pipeline.reduce`` work identically.
if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ngps_pipeline.config import config, pypeit_cli, python_cli


def run(cmd: list, cwd: Path | None = None, log_to: Path | None = None,
        check: bool = True) -> int:
    """Run a subprocess, optionally logging stdout+stderr to a file."""
    print(f">>> {' '.join(map(str, cmd))}", flush=True)
    if log_to is None:
        return subprocess.run(cmd, cwd=cwd, check=check).returncode
    with log_to.open('a') as f:
        f.write(f"\n>>> {' '.join(map(str, cmd))}\n")
        return subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                              check=check).returncode


def run_parallel(jobs: list, label: str = 'job') -> dict:
    """Run a list of (key, callable) jobs concurrently with one thread
    per job (subprocess work releases the GIL).  Returns a dict
    {key: result-or-exception}.  Prints a one-line lifecycle log per
    job for the user to follow progress."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out: dict = {}
    if not jobs:
        return out
    print(f'[parallel-{label}] launching {len(jobs)} jobs: '
          f'{[k for k, _ in jobs]}', flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        fut2key = {ex.submit(fn): k for k, fn in jobs}
        for fut in as_completed(fut2key):
            k = fut2key[fut]
            try:
                out[k] = fut.result()
                print(f'[parallel-{label}] [{k}] done', flush=True)
            except Exception as e:
                out[k] = e
                print(f'[parallel-{label}] [{k}] FAILED: {e}',
                      file=sys.stderr, flush=True)
    return out


# ---------------------------------------------------------------------
# Pre-flight: raw header sanity
# ---------------------------------------------------------------------


def _autofill_missing_headers(raw_dir: Path) -> dict:
    """Pre-flight header sanity for raw FITS frames.

    Walks every ``ngps_*.fits`` in ``raw_dir``.  When a frame has
    ``IMGTYPE in {SCI, STD, SKY}`` but its ``NAME`` keyword is
    missing/empty, write a deterministic placeholder so pypeit's
    ``metadata.construct_basename`` (which does ``target.replace(' ', '')``)
    doesn't crash with ``'NoneType' object has no attribute 'replace'``.

    Placeholder priority:
      1. ``anon_J<RA><DEC>`` from TELRA/TELDEC if both parse.
      2. ``frame_<seq>`` from the filename otherwise.

    Returns ``{key: [patched_filename, ...]}`` so the caller can log
    a single summary line.  Only NAME is patched -- other keys have
    pypeit-side fallbacks.
    """
    from astropy.io import fits
    patched: dict[str, list[str]] = {'NAME': []}
    for p in sorted(raw_dir.glob('ngps_*.fits')):
        try:
            with fits.open(p, mode='update', memmap=False) as h:
                ph = h[0].header
                igt = str(ph.get('IMGTYPE', '') or '').strip().upper()
                if igt not in ('SCI', 'STD', 'SKY'):
                    continue
                nm = ph.get('NAME')
                if nm is not None and str(nm).strip():
                    continue
                m = re.match(r'ngps_\d+_(\d+)\.fits$', p.name)
                seq = m.group(1) if m else 'unknown'
                telra  = (str(ph.get('TELRA')  or '')).strip()
                teldec = (str(ph.get('TELDEC') or '')).strip()
                if telra and teldec:
                    ra_compact  = re.sub(r'[^0-9.]', '', telra)[:6]
                    sign = '+' if not teldec.lstrip().startswith('-') else '-'
                    dec_compact = re.sub(r'[^0-9.]', '', teldec)[:5]
                    placeholder = f'anon_J{ra_compact}{sign}{dec_compact}'
                else:
                    placeholder = f'frame_{seq}'
                ph['NAME'] = (placeholder,
                              'autofilled by ngps_pipeline.reduce')
                h.flush()
                patched['NAME'].append(f'{p.name} -> NAME={placeholder!r}')
        except Exception as exc:
            print(f'[autofill-headers] {p.name}: {exc}', file=sys.stderr)
    return patched


# ---------------------------------------------------------------------
# Step 1+2: per-channel pypeit_setup + run_pypeit
# ---------------------------------------------------------------------


def _pick_setup_letter(setup_files_dir: Path, chan: str) -> str | None:
    """Read pypeit_setup's <chan>.sorted output and pick the Setup letter
    whose binning is REAL (not the '0,0' sentinel produced when an arc
    frame's per-channel image extension is missing).  Prefer the setup
    that contains both 'standard' and 'science' frametypes; fall back to
    the largest non-'0,0' setup."""
    sorted_path = setup_files_dir / f'p200_ngps_{chan}.sorted'
    if not sorted_path.exists():
        return None
    text = sorted_path.read_text()
    # Split into per-setup blocks
    setups: dict[str, dict] = {}
    cur_letter = None
    cur_binning = None
    cur_lines = []
    for line in text.splitlines():
        m = re.match(r'^\s*Setup\s+([A-Z])\s*$', line)
        if m:
            if cur_letter is not None:
                setups[cur_letter] = dict(binning=cur_binning, lines=cur_lines)
            cur_letter = m.group(1)
            cur_binning = None
            cur_lines = []
            continue
        m = re.match(r'^\s*binning:\s*(\S+)\s*$', line)
        if m and cur_letter:
            cur_binning = m.group(1)
            continue
        if cur_letter and line.strip().startswith('ngps_'):
            cur_lines.append(line)
    if cur_letter is not None:
        setups[cur_letter] = dict(binning=cur_binning, lines=cur_lines)
    # Score: prefer setups with real binning AND containing both std + sci
    best = None
    best_score = -1
    for letter, info in setups.items():
        if not info['binning'] or info['binning'] == '0,0':
            continue
        body = '\n'.join(info['lines'])
        has_std = 'standard' in body
        has_sci = 'science' in body
        score = (has_std + has_sci) * 1000 + len(info['lines'])
        if score > best_score:
            best_score = score
            best = letter
    return best


def setup_channel(chan: str, raw_dir: Path, work_dir: Path,
                  log_dir: Path, force: bool = False) -> Path | None:
    """Run ``pypeit_setup -s p200_ngps_<chan>`` for one channel.

    Strategy: first run WITHOUT ``-c`` so pypeit emits the full sorted
    file with all configurations.  Pick the setup letter whose binning
    is real (not '0,0') and that contains both std + sci.  Then re-run
    pypeit_setup with that letter to write the per-setup .pypeit file.
    """
    chan_dir = work_dir / f'setup_{chan}'
    log = log_dir / f'setup_{chan}.log'
    if chan_dir.exists() and force:
        import shutil
        shutil.rmtree(chan_dir)
    chan_dir.mkdir(parents=True, exist_ok=True)
    # Phase 1: discover all setups
    try:
        run([pypeit_cli('pypeit_setup'),
             '-s', f'p200_ngps_{chan}',
             '-r', str(raw_dir),
             '-d', str(chan_dir)],
            log_to=log)
    except subprocess.CalledProcessError as e:
        print(f'[{chan}] pypeit_setup discovery failed: {e}', file=sys.stderr)
        return None
    letter = _pick_setup_letter(chan_dir / 'setup_files', chan)
    if letter is None:
        print(f'[{chan}] no usable setup (all configs binning=0,0 or empty)',
              file=sys.stderr)
        return None
    # Phase 2: write the per-setup .pypeit
    setup_subdir = chan_dir / f'p200_ngps_{chan}_{letter}'
    pypeit_file = setup_subdir / f'p200_ngps_{chan}_{letter}.pypeit'
    if pypeit_file.exists() and not force:
        return pypeit_file
    try:
        run([pypeit_cli('pypeit_setup'),
             '-s', f'p200_ngps_{chan}',
             '-r', str(raw_dir),
             '-d', str(chan_dir),
             '-c', letter],
            log_to=log)
    except subprocess.CalledProcessError as e:
        print(f'[{chan}] pypeit_setup -c {letter} failed: {e}',
              file=sys.stderr)
        return None
    print(f'[{chan}] using Setup {letter}', flush=True)
    return pypeit_file if pypeit_file.exists() else None


def run_pypeit_on_file(pf: Path, log_to: Path,
                       force: bool = False) -> bool:
    """Run ``run_pypeit <file>``.  Returns True on success.  Skips if
    Science/ already has spec1d files unless ``force=True``.

    With ``force=True`` we pass ``--overwrite`` so PypeIt regenerates
    both spec1d AND spec2d for every science exposure; without it,
    PypeIt sees existing spec2d files and silently skips re-extraction
    (any code change that should have re-run extraction is then a
    no-op until the spec2d files are deleted)."""
    sci_dir = pf.parent / 'Science'
    existing = list(sci_dir.glob('spec1d_*.fits')) if sci_dir.exists() else []
    if existing and not force:
        print(f'[{pf.parent.name}] reusing {len(existing)} existing spec1d '
              f'files; skipping run_pypeit (use --force to rerun)', flush=True)
        return True
    cmd = [pypeit_cli('run_pypeit'), pf.name]
    if force:
        cmd.append('--overwrite')
    try:
        run(cmd, cwd=pf.parent, log_to=log_to)
        return True
    except subprocess.CalledProcessError as e:
        print(f'[{pf.parent.name}] run_pypeit failed: {e}', file=sys.stderr)
        return False


# ---------------------------------------------------------------------
# Step 3+4: sensfunc + flux_calib per channel
# ---------------------------------------------------------------------


def find_standard_spec1d(setup_dir: Path) -> Path | None:
    """Pick the first spec1d filename that mentions a known standard."""
    science = setup_dir / 'Science'
    if not science.exists():
        return None
    for s1d in sorted(science.glob('spec1d_*.fits')):
        for std in STANDARDS:
            if std.lower() in s1d.name.lower():
                return s1d
    return None


def make_sensfunc(std_spec1d: Path, log_to: Path,
                  force: bool = False) -> Path | None:
    """Run ``pypeit_sensfunc`` on the standard's spec1d.  Returns the
    produced sensfunc file path or ``None`` on failure."""
    sens = std_spec1d.with_name(f'sens_{std_spec1d.name}')
    if sens.exists() and not force:
        print(f'[sens] reusing {sens.name}', flush=True)
        return sens
    try:
        run([pypeit_cli('pypeit_sensfunc'), str(std_spec1d.name),
             '--algorithm', 'UVIS', '-o', str(sens.name)],
            cwd=std_spec1d.parent, log_to=log_to)
    except subprocess.CalledProcessError as e:
        print(f'[sens] failed: {e}', file=sys.stderr)
        return None
    return sens if sens.exists() else None


def flux_calibrate_channel(setup_dir: Path, sens: Path,
                           log_to: Path) -> int:
    """Build flux.flux and run pypeit_flux_calib on every spec1d in
    setup_dir/Science.  Returns count of files flux-calibrated."""
    science = setup_dir / 'Science'
    spec1ds = sorted(science.glob('spec1d_*.fits'))
    spec1ds = [s for s in spec1ds if not s.name.startswith('sens_')]
    if not spec1ds:
        return 0
    flux_file = science / 'flux.flux'
    with flux_file.open('w') as f:
        f.write('flux read\n')
        f.write('     filename | sensfile\n')
        for i, s in enumerate(spec1ds):
            sens_col = sens.name if i == 0 else ''
            f.write(f'  {s.name} | {sens_col}\n')
        f.write('flux end\n')
    try:
        run([pypeit_cli('pypeit_flux_calib'), 'flux.flux'],
            cwd=science, log_to=log_to)
    except subprocess.CalledProcessError as e:
        print(f'[flux] {setup_dir.name} failed: {e}', file=sys.stderr)
        return 0
    return len(spec1ds)


# ---------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('date', help='UT date in YYYYMMDD format')
    ap.add_argument('--channels', default=','.join(CHANNELS),
                    help='Comma-separated channel subset (default: r,g,i,u)')
    ap.add_argument('--force', action='store_true',
                    help='Re-run every step even if outputs exist.')
    ap.add_argument('--skip-setup', action='store_true')
    ap.add_argument('--skip-run', action='store_true')
    ap.add_argument('--skip-flux', action='store_true')
    ap.add_argument('--skip-coadd', action='store_true')
    ap.add_argument('--reduction-name', default='default',
                    help='Label used when importing into the GUI db. '
                         'Default: "default" (the night-wide reduction).')
    ap.add_argument('--reduction-target', default=None,
                    help='Restrict the db import to one target (per-object '
                         're-reduction).')
    ap.add_argument('--reduction-params', default=None,
                    help='JSON dict describing the pypeit overrides used; '
                         'stored verbatim on the reductions row for GUI '
                         'display.')
    ap.add_argument('--skip-db-import', action='store_true',
                    help="Don't auto-import this reduction into the GUI "
                         "db. Use when a driver script controls the import "
                         "itself.")
    ap.add_argument('--coadd-mode', default='1d',
                    choices=['1d', 'both'],
                    help='Coadd path(s) to run.  "1d" = inverse-variance '
                         'per-frame-OPT-then-1d-coadd path (outputs in '
                         '``merged/`` and ``merged_per_channel/``).  '
                         '"both" also runs ``pypeit_coadd_2dspec`` for a '
                         'single OPT extraction on the stacked 2D image, '
                         'with 2D outputs in ``merged_2d/`` and '
                         '``merged_per_channel_2d/``.  Default is "1d" '
                         'because pypeit coadd_2dspec has a directory '
                         'race in QA/PNGs/ that drops whichever channel '
                         'loses (commonly I); the parallel std-channel '
                         'mkdir conflicts surface as FileExistsError + '
                         'FileNotFoundError tracebacks and leave the '
                         'merged_per_channel_2d/<target>_<chan>.fits '
                         'output missing.  Use "both" once the lock in '
                         'finalize.py serialises the pypeit subprocess.')
    args = ap.parse_args()

    work_root = config['work_dir']
    raw_dir = work_root / args.date / 'raw'
    work_dir = work_root / args.date
    if not raw_dir.exists():
        print(f'Raw data directory not found: {raw_dir}', file=sys.stderr)
        return 1

    log_dir = work_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    # 0: header sanity -- patch missing NAME on SCI/STD/SKY frames in
    # place so pypeit's construct_basename doesn't NoneType-crash.
    autofill = _autofill_missing_headers(raw_dir)
    if autofill.get('NAME'):
        print(f'[autofill-headers] patched NAME on {len(autofill["NAME"])} '
              f'frame(s):', flush=True)
        for line in autofill['NAME']:
            print(f'  - {line}', flush=True)

    channels = [c for c in args.channels.split(',') if c.strip()]

    # 1: pypeit_setup per channel (cheap; sequential)
    pf_files: dict[str, Path] = {}
    for chan in channels:
        if args.skip_setup:
            chan_dir = work_dir / f'setup_{chan}'
            # Setup-letter is whatever pypeit_setup chose (B for nights
            # where the 'C=0,0' bad-binning sentinel landed in the C
            # slot, A for some others, etc.).  Glob for the per-setup
            # subdir.
            candidates = sorted(chan_dir.glob(f'p200_ngps_{chan}_*'))
            pypeit_files = [c / f'{c.name}.pypeit' for c in candidates
                            if (c / f'{c.name}.pypeit').exists()]
            pf_files[chan] = pypeit_files[0] if pypeit_files else None
        else:
            pf_files[chan] = setup_channel(chan, raw_dir, work_dir,
                                            log_dir, force=args.force)
        if pf_files[chan] is None:
            print(f'[{chan}] no .pypeit file; skipping', file=sys.stderr)

    # 2: run_pypeit per channel IN PARALLEL (slow; one subprocess per
    # channel, ~5-15 min each on this machine)
    setup_dirs: dict[str, Path] = {}
    if not args.skip_run:
        jobs = [(chan,
                 lambda pf=pf, ch=chan: run_pypeit_on_file(
                     pf, log_to=log_dir / f'run_{ch}.log',
                     force=args.force))
                for chan, pf in pf_files.items() if pf is not None]
        results = run_parallel(jobs, label='run_pypeit')
        for chan, ok in results.items():
            if ok is True:
                setup_dirs[chan] = pf_files[chan].parent
    else:
        setup_dirs = {chan: pf.parent for chan, pf in pf_files.items()
                      if pf is not None}

    # 3+4: sensfunc + flux_calib per channel IN PARALLEL (each is a
    # short-ish subprocess but trivially independent)
    if not args.skip_flux:
        def sens_and_flux(chan: str, setup_dir: Path) -> int:
            std_s1d = find_standard_spec1d(setup_dir)
            if std_s1d is None:
                print(f'[{chan}] no recognized standard spec1d; '
                      f'skipping flux cal', file=sys.stderr)
                return 0
            sens = make_sensfunc(std_s1d, log_to=log_dir / f'sens_{chan}.log',
                                 force=args.force)
            if sens is None:
                return 0
            return flux_calibrate_channel(setup_dir, sens,
                                          log_to=log_dir / f'flux_{chan}.log')
        jobs = [(chan, lambda sd=sd, ch=chan: sens_and_flux(ch, sd))
                for chan, sd in setup_dirs.items()]
        results = run_parallel(jobs, label='sens+flux')
        for chan, n in results.items():
            if isinstance(n, int):
                print(f'[{chan}] flux-calibrated {n} spec1d files', flush=True)

    # ---------------------------------------------------- 5: finalize
    # Central-slit trace selection, per-channel coadd, per-channel
    # empirical telluric correction, and inverse-variance-weighted
    # multi-channel merge.  Lives at ``ngps_pipeline.finalize`` --
    # the same external package as this module, deliberately OUTSIDE
    # the pypeit/ source tree (only the p200_ngps Spectrograph class
    # belongs in pypeit/spectrographs/).  A user running stock
    # PypeIt + the NGPS spectrograph patch can reduce a night with
    # vanilla ``run_pypeit`` + standard pypeit_coadd_*; this layer
    # adds NGPS-specific post-extraction work that has no generic
    # pypeit equivalent.
    if not args.skip_coadd:
        cmd = [python_cli(), '-m', 'ngps_pipeline.finalize',
               args.date, '--coadd-mode', args.coadd_mode]
        if args.force:
            cmd.append('--force')
        try:
            # ngps_pipeline.finalize must be importable from the
            # subprocess; if pypeit/ngps_pipeline are pip-installed
            # the subprocess can run from anywhere, otherwise the
            # parent's cwd (where the user invoked reduce.py) is
            # inherited.
            run(cmd, log_to=log_dir / 'ngps_finalize.log')
        except subprocess.CalledProcessError as e:
            print(f'[ngps_finalize] failed: {e}', file=sys.stderr)
            return 1
        merged_dir = work_dir / 'merged'
        produced = sorted(merged_dir.glob('*.fits'))
        print(f'\n[merge] produced {len(produced)} merged spectra in '
              f'{merged_dir}', flush=True)

    # ---- Auto-import into the GUI database (idempotent upsert) ------
    if not args.skip_db_import:
        try:
            import json as _json
            from ngps_pipeline import db as _ngps_db
            params = (_json.loads(args.reduction_params)
                      if args.reduction_params else None)
            counts = _ngps_db.import_night(
                args.date,
                reduction_name=args.reduction_name,
                reduction_params=params,
                reduction_target=args.reduction_target,
                work_root=work_dir)
            print(f'[db] imported {args.date} / '
                  f'reduction={args.reduction_name}: {counts}', flush=True)
        except Exception as exc:
            print(f'[db] import failed: {exc}', file=sys.stderr)

    return 0


if __name__ == '__main__':
    sys.exit(main())
