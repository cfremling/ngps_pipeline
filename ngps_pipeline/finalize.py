#!/usr/bin/env python3
"""
Per-channel airmass-scaled empirical telluric correction for NGPS,
followed by a custom inverse-variance-weighted multi-channel merge.

Telluric correction is applied PER CHANNEL before stitching.  Doing it
on the merged 4-channel spectrum suffers from inter-channel aliasing
at the R/I overlap (where the A-band sits): R and I have independently
calibrated wavelength solutions and slightly different pixel sampling,
so a one-shot coadd-then-divide produces high-frequency spikes at the
A-band edges that the matlab DRP avoids by working per-channel.

Pipeline:
  1. For each channel that has spec1d files for the standard + science,
     run ``pypeit_coadd_1dspec`` on just that channel's per-slice
     spec1d files to make a single per-channel 1D.  Cached in
     ``work/<sub>/merged_per_channel/<target>_<CHAN>.fits``.
  2. Per channel: compute T_chan(lambda) = (flux_std / CALSPEC) /
     continuum_fit, where the continuum fit excludes telluric windows
     and known stellar lines (Balmer in Feige34/Feige110).  T is
     valid only inside that channel's telluric windows; elsewhere set
     to 1.
  3. Per channel: T_sci = T_chan ** (airmass_sci / airmass_std).  Apply
     to science: f_corr = f_sci / T_sci, ivar_corr = ivar_sci * T_sci^2.
  4. Custom merge: union of per-channel corrected files, inverse-
     variance weighted onto a uniform-linear output grid.  In overlaps
     each channel is interpolated and combined by ivar; in single-
     channel regions only that channel contributes.

Per-channel telluric windows (Angstrom):
    r : (6850-6940)  B-band O2
        (7160-7330)  weak O2 / H2O
        (7570-7700)  A-band O2
    i : (7570-7700)  A-band O2 (blue edge of i, overlaps r)
        (8120-8350)  H2O 8200
        (8950-9650)  H2O 9300
    g, u : none

Usage:
    python -m ngps_pipeline.finalize <date_subdir>   # e.g. 20260501

This module ships inside the external ``ngps_pipeline`` package
(``ngps_pipeline.finalize``) alongside ``ngps_pipeline.reduce`` and
``ngps_pipeline.trace_predict``; it does NOT live inside the
``pypeit/`` source tree (only the ``p200_ngps`` Spectrograph class
belongs there, and that is the ONLY NGPS file inside pypeit/).  A
user running stock PypeIt + the NGPS spectrograph patch can reduce
a night with vanilla ``run_pypeit`` + standard pypeit_coadd_*
without ``ngps_pipeline`` at all; this layer adds the
post-extraction NGPS workflow (slit-anchored trace selection,
frame-consistency filter, Pass D/E night-stat outlier handling,
empirical telluric correction, multi-channel merge, optional 2D
coadd).

Output:
    work/<sub>/merged/<target>.fits          (replaces the multi-channel
                                              pypeit_coadd_1dspec output)
    work/<sub>/merged_per_channel/           (per-channel coadds + corr)
"""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from astropy.io import fits

from ngps_pipeline import trace_predict as _trace_predict
from ngps_pipeline.config import config, pypeit_cli

# pypeit_coadd_2dspec calls Path.mkdir() without exist_ok=True on
# QA_coadd/PNGs, so when finalize.py launches several channels in
# parallel they race; one wins, the rest crash with a FileExistsError +
# a follow-on FileNotFoundError and drop the affected channel
# entirely (typically the I channel never makes it through). This
# lock serialises the subprocess invocations to avoid the race until
# pypeit is patched upstream.
_COADD2D_PYPEIT_LOCK = threading.Lock()


# Maximum concurrent post-extraction worker threads.  Each worker
# spawns at most one ``pypeit_coadd_1dspec`` subprocess at a time, so
# hardware parallelism is ~min(workers, CPU cores).  Default
# ``os.cpu_count()`` -- finalize runs AFTER the per-channel
# ``run_pypeit`` / sensfunc / flux-cal phases complete, so the whole
# machine is free.  Override with ``NGPS_FINALIZE_WORKERS=N`` to
# throttle on shared hosts.
def _max_workers() -> int:
    default = os.cpu_count() or 4
    try:
        n = int(os.environ.get('NGPS_FINALIZE_WORKERS', str(default)))
    except ValueError:
        n = default
    return max(1, n)

# This script lives at PypeIt/pypeit/scripts/, so walk up to the
# NGPS_Pypeit project root (3 parents up from this file's PARENT
# = pypeit/scripts/ -> pypeit/ -> PypeIt/ -> NGPS_Pypeit/).
# Where reductions live.  Resolved at config-load time from the
# ``work_dir`` setting in ngps_pipeline.toml (or its default).
WORK_ROOT = config['work_dir']
# NB: there is intentionally no external CALSPEC directory dependency.
# The CALSPEC truth flux for the std star is read from each channel's
# pypeit_sensfunc-produced ``sens_*.fits`` file (the
# ``SENS_STD_MODEL_FLAM`` column), so the package is self-contained
# and works on any machine that has run pypeit's sensfunc step.
#
# Equally: there is no .venv path lookup.  PypeIt CLIs are resolved
# via ``ngps_pipeline.config.pypeit_cli`` which uses
# ``sys.executable``'s sibling, so a pip-installed pypeit just works.
CHANNELS = ('r', 'g', 'i', 'u')

# Per-channel telluric windows (Angstrom) where the empirical T is
# allowed to be < 1.  Outside these the correction is the identity,
# so the U/G channels (with no significant atmospheric absorption in
# their wavelength range) get T = 1 everywhere.
# i-band water window widened from (8950, 9650) to (8900, 9700) per
# the 20260501 sweep_tellfit (diagnostics/sweep_tellfit_i.md): the
# default boundary clipped the band wings, leaving ~1pp of avoidable
# residual just outside the window.
TELLURIC_WINDOWS = {
    'r': [(6850, 6940), (7160, 7330), (7570, 7700)],
    'i': [(7570, 7700), (8120, 8350), (8900, 9700), (10300, 11500)],
    'g': [],
    'u': [],
}

# Stellar features to mask out of the continuum fit (Balmer + He I) so
# they don't bias the empirical-T continuum normalization for the
# common standards (Feige 34, Feige 110, BD+28, BD+25, G191B2B).
STELLAR_LINES = [
    (3950, 3990),  # H-epsilon
    (4080, 4120),  # H-delta
    (4310, 4360),  # H-gamma
    (4830, 4895),  # H-beta
    (4690, 4730),  # He II 4686 (sdO/wd)
    (5400, 5500),  # weak He / metal blend
    (5860, 5900),  # He I 5876
    (6520, 6605),  # H-alpha
    (6660, 6690),  # He I 6678
    (7050, 7080),  # He I 7065
]


# =====================================================================
# Subprocess helpers
# =====================================================================

# PypeIt CLI lookup is delegated to ngps_pipeline.config.pypeit_cli
# (imported above); the local ``venv_cli`` shim used to live here.


def run(cmd, cwd=None, log_to=None):
    print(f'>>> {" ".join(map(str, cmd))}', flush=True)
    if log_to is None:
        return subprocess.run(cmd, cwd=cwd, check=True).returncode
    with log_to.open('a') as f:
        f.write(f'\n>>> {" ".join(map(str, cmd))}\n')
        return subprocess.run(cmd, cwd=cwd, stdout=f,
                              stderr=subprocess.STDOUT, check=True).returncode


# =====================================================================
# spec1d discovery and coadd
# =====================================================================

def parse_target(spec1d: Path) -> str | None:
    """Extract target name from spec1d_*<target>*_NGPS_<chan>_*.fits."""
    m = re.search(r'spec1d_ngps_\d+_\d+-(.+?)_NGPS_[ugri]_', spec1d.name)
    return m.group(1) if m else None


def collate_per_channel(work_subdir: Path,
                        ) -> dict[str, dict[str, list[Path]]]:
    """Returns {target: {chan: [spec1d, ...]}}."""
    out: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for chan in CHANNELS:
        # Setup-letter is whatever pypeit_setup picked (B for nights
        # where 'C=0,0' is the bad-binning sentinel, A for some others);
        # glob for the real per-setup subdir under setup_<chan>/.
        chan_dir = work_subdir / f'setup_{chan}'
        sci_dirs = sorted(chan_dir.glob(f'p200_ngps_{chan}_*/Science'))
        if not sci_dirs:
            continue
        sci = sci_dirs[0]
        for s1d in sorted(sci.glob('spec1d_*.fits')):
            if s1d.name.startswith('sens_'):
                continue
            tgt = parse_target(s1d)
            if tgt:
                out[tgt][chan].append(s1d)
    return out


def all_obj_ids(spec1d: Path) -> list[str]:
    """Return ONE SpecObj name per slit (the brightest unique-name in
    each slit).  All three image-slicer slits image the same source,
    so coadding all three slits' SpecObjs recovers the full source
    flux (which would be ~3x what a single slit captures).  PypeIt's
    coadd1d will inverse-variance-weight them when combining.

    PypeIt sometimes writes duplicate-NAME entries (re-found objects);
    those are excluded since pypeit_coadd_1dspec rejects any obj_id
    that resolves to multiple SpecObjs."""
    try:
        with fits.open(spec1d, memmap=False) as h:
            specobjs = [hdu for hdu in h if hdu.name.startswith('SPAT')]
            if not specobjs:
                return []
            from collections import Counter
            name_counts = Counter(hdu.name for hdu in specobjs)
            # Bucket by slit id
            by_slit: dict[int, list] = {}
            for hdu in specobjs:
                m = re.search(r'SLIT(\d+)', hdu.name)
                if not m:
                    continue
                if name_counts[hdu.name] > 1:
                    continue  # duplicate -- pypeit_coadd_1dspec rejects
                by_slit.setdefault(int(m.group(1)), []).append(hdu)
            picks: list[str] = []
            for sid in sorted(by_slit):
                best, best_metric = None, -np.inf
                for hdu in by_slit[sid]:
                    try:
                        flux = hdu.data['OPT_FLAM']
                        ivar = hdu.data['OPT_FLAM_IVAR']
                    except (KeyError, TypeError):
                        try:
                            flux = hdu.data['OPT_COUNTS']
                            ivar = hdu.data['OPT_COUNTS_IVAR']
                        except (KeyError, TypeError):
                            continue
                    with np.errstate(invalid='ignore'):
                        metric = float(np.nansum(
                            flux * np.sqrt(np.maximum(ivar, 0))))
                    if metric > best_metric:
                        best_metric = metric
                        best = hdu.name
                if best is not None:
                    picks.append(best)
            return picks
    except Exception as e:
        print(f'  [warn] could not read SpecObjs in {spec1d.name}: {e}',
              file=sys.stderr)
        return []


# Back-compat shim: callers using best_obj_id() still get the central
# slit's pick (used elsewhere in diagnostics scripts that intentionally
# only care about the high-SNR central slit for QA metrics).
def best_obj_id(spec1d: Path) -> str | None:
    """Return the central slit's single best SpecObj name (for QA
    only).  For the production coadd that goes into the merged 1D, use
    ``all_obj_ids`` which returns one pick per slit so the slicer's
    three slices get coadded together."""
    picks = all_obj_ids(spec1d)
    if not picks:
        return None
    # Pick the central slit by SLIT id ordering (median).
    slit_pairs = []
    for name in picks:
        m = re.search(r'SLIT(\d+)', name)
        if m:
            slit_pairs.append((int(m.group(1)), name))
    if not slit_pairs:
        return picks[0]
    slit_pairs.sort()
    return slit_pairs[len(slit_pairs) // 2][1]


def list_specobjs_on_slit(spec1d: Path,
                          slit_id: int) -> list[tuple[int, int, str]]:
    """Return [(SPAT, SLIT, OBJID), ...] for SpecObjs on EXACTLY the
    given slit_id.  Sorted by SPAT.

    The std star defines the central-slit SLIT id per channel
    (see ``identify_std_slit_and_spat``); every science pick on that
    channel MUST anchor on the same slit_id.  Earlier code took the
    "median SLIT id seen in the science spec1d" as central, which
    silently picks a side slit when only 2 of the 3 slicer slits had
    findobj detections in a given frame -- that bug is what
    ``slit_id``-anchoring fixes."""
    out = []
    try:
        with fits.open(spec1d, memmap=False) as h:
            for hdu in h[1:]:
                m = re.match(r'SPAT(\d+)-SLIT(\d+)-DET01', hdu.name)
                if m and int(m.group(2)) == slit_id:
                    out.append((int(m.group(1)), int(m.group(2)), hdu.name))
    except Exception as e:
        print(f'  [warn] could not read SpecObjs in {spec1d.name}: {e}',
              file=sys.stderr)
        return []
    return sorted(out)


def _specobj_brightness(hdu) -> float:
    """OPT-counts brightness metric used to break ties when multiple
    SpecObjs land on the same slit."""
    try:
        flux = hdu.data['OPT_COUNTS']
        ivar = hdu.data['OPT_COUNTS_IVAR']
    except (KeyError, TypeError):
        return -np.inf
    with np.errstate(invalid='ignore'):
        return float(np.nansum(flux * np.sqrt(np.maximum(ivar, 0))))


def identify_std_slit_and_spat(std_spec1d: Path
                               ) -> tuple[int, int] | None:
    """For the standard star, identify the central-slicer-slit SLIT id
    (= the slit with the brightest SpecObj; by acquisition design the
    std lands on the central slice) and return ``(slit_id, spat)`` of
    that brightest SpecObj.

    Used as the per-channel ANCHOR for science extraction: every
    science pick must be on this slit_id, and closest-to-this-spat
    (modulo AD + acquisition).  Defining "central slit" via the std's
    brightest detection is robust against findobj failures on the
    other slicer slices (which are different patches of sky and may
    or may not have detections).

    Returns ``None`` if the std's spec1d has no SpecObjs."""
    try:
        with fits.open(std_spec1d, memmap=False) as h:
            best = (-np.inf, None, None)  # (metric, slit_id, spat)
            for hdu in h[1:]:
                m = re.match(r'SPAT(\d+)-SLIT(\d+)-DET01', hdu.name)
                if not m:
                    continue
                metric = _specobj_brightness(hdu)
                if metric > best[0]:
                    best = (metric, int(m.group(2)), int(m.group(1)))
    except Exception:
        return None
    if best[1] is None:
        return None
    return best[1], best[2]


# Maximum SPAT distance, in original-binning pixels, between a
# central-slit SpecObj and the target SPAT (= std's central-slit SPAT
# in the first detection pass, or the AD-predicted SPAT in the
# fallback pass) before the SpecObj is rejected as "not the science
# target".  Total expected drift = acquisition RMS (~few pix) +
# atmospheric dispersion (a few-to-~10 pix at high airmass / far from
# parallactic) + flexure (a few pix).  ~30 pix is a generous envelope
# at binspat=2 (~15 arcsec); a SpecObj farther than this is almost
# certainly an unrelated source on the central slit.
SCIENCE_TRACE_TOL_PIX = 30



def closest_to_std_obj_id(spec1d: Path, slit_id: int, target_spat: int,
                          max_distance: int | None = None
                          ) -> tuple[int, str] | None:
    """Pick the SpecObj on slit ``slit_id`` whose SPAT is closest to
    ``target_spat`` (the std's central-slit SPAT in pass-1, or the
    AD-predicted SPAT in pass-2).

    ``slit_id`` is the std's central slit on this channel (per
    ``identify_std_slit_and_spat``).  Anchoring on the std's slit_id
    rather than re-deriving "central slit" from the science file
    eliminates the median-of-detected-slits bug where a science file
    with only 2 of 3 slicer slits findobj-detected silently falls
    back to a side-slit pick.

    Returns ``(picked_spat, obj_id)`` or ``None`` if either no SpecObj
    on this slit exists, or the closest one is farther than
    ``max_distance`` pixels from ``target_spat``."""
    on_slit = list_specobjs_on_slit(spec1d, slit_id)
    if not on_slit:
        return None
    sp, _, name = min(on_slit, key=lambda x: abs(x[0] - target_spat))
    if max_distance is not None and abs(sp - target_spat) > max_distance:
        return None
    return sp, name


# Per-channel "clean continuum" wavelength windows used by the
# pre-coadd frame consistency check.  These match the windows used in
# the OPT-extraction sweep doc (sweep_extraction_all_channels.md) so
# the rate metric is computed where the std's flux is smooth and away
# from the narrow per-channel telluric/stellar features.
_FRAME_RATE_WINDOWS = {
    'r': (6300, 6400),
    'g': (4900, 5000),
    'i': (8400, 8500),
    'u': (3700, 3800),
}

# Reject a frame from the coadd if its per-second median continuum
# rate (counts/exptime) is more than this factor higher OR lower than
# the median rate of the OTHER frames in the coadd.  Catches cosmic-ray
# contaminated short exposures (e.g. UT 20260501 frame 0092 of
# ZTF26aatdbpf_o1 had ~9x the per-second rate of frames 0093/0094).
_FRAME_RATE_OUTLIER_FACTOR = 2.5


def _filter_consistent_frames(rows: list[tuple[Path, str]],
                              channel: str
                              ) -> tuple[list[tuple[Path, str]],
                                         list[dict]]:
    """Drop frames whose per-second continuum rate is wildly
    inconsistent with the others.  Returns (kept_rows, dropped_info)."""
    if len(rows) < 2:
        return rows, []
    win = _FRAME_RATE_WINDOWS.get(channel)
    if win is None:
        return rows, []
    rates = []
    for fp, oid in rows:
        try:
            with fits.open(fp, memmap=False) as h:
                exptime = float(h[0].header.get('EXPTIME', 0.0))
                if exptime <= 0:
                    rates.append((fp, oid, np.nan, 0.0)); continue
                d = h[oid].data
                w = d['OPT_WAVE']
                f = d['OPT_COUNTS']
                ok = (w > win[0]) & (w < win[1]) & np.isfinite(f)
                if not ok.any():
                    rates.append((fp, oid, np.nan, exptime)); continue
                med_counts = float(np.nanmedian(f[ok]))
                rates.append((fp, oid, med_counts / exptime, exptime))
        except Exception:
            rates.append((fp, oid, np.nan, 0.0))
    valid = [r for *_, r, _ in rates if np.isfinite(r) and r > 0]
    if len(valid) < 2:
        return rows, []
    median_rate = float(np.median(valid))
    keep, dropped = [], []
    for fp, oid, rate, exptime in rates:
        if not np.isfinite(rate) or rate <= 0:
            keep.append((fp, oid)); continue
        ratio = rate / median_rate
        if ratio > _FRAME_RATE_OUTLIER_FACTOR \
                or ratio < (1.0 / _FRAME_RATE_OUTLIER_FACTOR):
            dropped.append({
                'path': fp, 'obj_id': oid,
                'rate_cps': rate, 'median_rate_cps': median_rate,
                'ratio': ratio, 'exptime': exptime,
            })
        else:
            keep.append((fp, oid))
    return keep, dropped


def coadd_from_rows(target: str, channel: str,
                    rows: list[tuple[Path, str]],
                    out_dir: Path, log_to: Path,
                    force: bool = False) -> Path | None:
    """Run ``pypeit_coadd_1dspec`` on a pre-picked list of
    ``(spec1d, obj_id)`` rows.  Caches the result.  Returns the
    per-channel 1D fits path or ``None`` on failure.

    The picking step is deliberately external so that science targets
    use the JOINT cross-channel ``constrained_pick_per_target`` (which
    enforces the hard NGPS constraint that all four channels share a
    single per-target acquisition offset modulo AD), while the
    standard star uses ``best_obj_id`` (brightest central-slit
    detection).  Doing the pick here would re-introduce per-channel
    independence."""
    if not rows:
        return None
    # Frame-consistency check: drop frames whose per-second continuum
    # rate is wildly different from the others (cosmic rays, saturation,
    # acquisition test exposures, etc.).
    rows, dropped = _filter_consistent_frames(rows, channel)
    for d in dropped:
        print(f'  [coadd-drop] {target} {channel} {d["path"].name} '
              f'obj={d["obj_id"]}: rate={d["rate_cps"]:.1f} cps '
              f'(exptime={d["exptime"]:.1f}) vs median '
              f'{d["median_rate_cps"]:.1f}, ratio={d["ratio"]:.2f}',
              file=sys.stderr)
    if not rows:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fits = out_dir / f'{target}_{channel.upper()}.fits'
    coadd_file = out_dir / f'{target}_{channel.upper()}.coadd1d'
    if out_fits.exists() and not force:
        return out_fits
    with coadd_file.open('w') as f:
        f.write('[coadd1d]\n')
        f.write(f"   coaddfile = '{out_fits.name}'\n")
        f.write("   scale_method = 'none'\n")
        # OPT extraction.  At binspec=3 pypeit's OPT extraction over-
        # reports flux by ~1.4x relative to BOX (and to CALSPEC truth);
        # diagnosed 2026-05-08 on Feige34 reductions of 20260402 (b=3)
        # vs 20260410 (b=2).  BOX_FLAM agrees with CALSPEC at both
        # binnings; for now we still use OPT downstream of
        # pypeit_flux_calib pending the upstream OPT-vs-binning fix.
        f.write("   ex_value = 'OPT'\n")
        f.write('\n')
        f.write('coadd1d read\n')
        f.write('   filename | obj_id\n')
        for fp, oid in rows:
            f.write(f'   {fp} | {oid}\n')
        f.write('coadd1d end\n')
    try:
        run([pypeit_cli('pypeit_coadd_1dspec'), coadd_file.name],
            cwd=out_dir, log_to=log_to)
    except subprocess.CalledProcessError as e:
        print(f'[coadd1d {target} {channel}] failed: {e}', file=sys.stderr)
        return None
    return out_fits if out_fits.exists() else None


def constrained_pick_per_target(target: str,
                                chan_map: dict[str, list[Path]],
                                std_spat_per_chan: dict[str, int],
                                std_slit_per_chan: dict[str, int],
                                geom: dict,
                                tol_acquire: int = SCIENCE_TRACE_TOL_PIX,
                                tol_constrained: int = 8,
                                ) -> tuple[dict[str, dict], float | None,
                                           dict[str, float]]:
    """Joint cross-channel trace pick that enforces the NGPS hard
    constraint that all four channels share a single per-target
    acquisition offset modulo AD (see
    ``ngps_channels_share_acquisition.md``).

    Two passes:

      Pass-1 (acquire):  pick the closest-to-(std+AD) central-slit
      SpecObj on each channel with a generous tolerance ``tol_acquire``
      (~30 pix).  Used only to estimate the per-target acquisition
      offset = median over channels of (picked_spat - std_spat - AD).

      Pass-2 (constrain): re-pick each channel at ``std_spat[ch] +
      AD[ch] + acquisition`` with the tight tolerance
      ``tol_constrained`` (~8 pix).  Channels whose pass-1 pick
      disagreed with the cross-channel acquisition estimate now find
      no SpecObj at the constrained SPAT and are correctly identified
      as "no real science detection on this channel" rather than
      latching onto an unrelated SpecObj on the central slit.

    Returns ``(chan_state, acquisition, ad_pix)``.  ``chan_state[ch]``
    is a dict containing the constrained pick rows, the predicted
    target SPAT, the acquisition offset, the AD model offset for that
    channel, and a detection_pass tag of 'A' (constrained pick
    succeeded) or None (channel needs manual extraction at
    ``target_spat`` with the std trace shape).  ``acquisition`` is the
    single per-target offset in pixels (None if pass-1 found nothing
    on any channel)."""
    # AD model per channel for this target's geometry
    ad_pix: dict[str, float] = {ch: 0.0 for ch in std_spat_per_chan}
    try:
        parallactic = _trace_predict.parallactic_angle_deg(
            geom['ra_deg'], geom['dec_deg'], geom['mjd'])
        ref_wave = _trace_predict.CHANNEL_LAMBDA_UM['g']
        for ch in std_spat_per_chan:
            ad_pix[ch] = _trace_predict.atmospheric_dispersion_pix(
                _trace_predict.CHANNEL_LAMBDA_UM[ch], ref_wave,
                geom['airmass'], geom['pa_deg'], parallactic)
    except Exception:
        # No usable geometry: AD = 0 in all channels, pure-acquisition
        # constraint still applies.
        pass

    # Pass-1: independent picks for acquisition estimation -- on the
    # std's slit only, never on side slits.
    pass1: dict[str, list[int]] = {}
    for chan, s1ds in chan_map.items():
        sspat = std_spat_per_chan.get(chan)
        slit_id = std_slit_per_chan.get(chan)
        if sspat is None or slit_id is None:
            continue
        guess = int(round(sspat + ad_pix.get(chan, 0.0)))
        spats = []
        for fp in s1ds:
            picked = closest_to_std_obj_id(fp, slit_id, guess,
                                           max_distance=tol_acquire)
            if picked is not None:
                spats.append(picked[0])
        if spats:
            pass1[chan] = spats

    if pass1:
        per_chan_med = {ch: float(np.median(sps)) for ch, sps in pass1.items()}
        acquisition = float(np.median([
            per_chan_med[ch] - std_spat_per_chan[ch] - ad_pix.get(ch, 0.0)
            for ch in per_chan_med]))
    else:
        acquisition = None

    # Pass-2: constrained pick per channel, anchored on std's slit_id
    chan_state: dict[str, dict] = {}
    for chan, s1ds in chan_map.items():
        sspat = std_spat_per_chan.get(chan)
        slit_id = std_slit_per_chan.get(chan)
        if sspat is None or slit_id is None:
            chan_state[chan] = {
                'rows': [], 'picked_spat': None, 'target_spat': None,
                'acquisition': acquisition, 'ad_pix': ad_pix.get(chan),
                'detection_pass': None,
            }
            continue
        if acquisition is None:
            # No pass-1 detection anywhere; nothing to constrain on.
            chan_state[chan] = {
                'rows': [], 'picked_spat': None,
                'target_spat': int(round(sspat + ad_pix.get(chan, 0.0))),
                'acquisition': None, 'ad_pix': ad_pix.get(chan),
                'detection_pass': None,
            }
            continue
        target_spat = int(round(sspat + ad_pix.get(chan, 0.0) + acquisition))
        rows: list[tuple[Path, str]] = []
        spats: list[int] = []
        for fp in s1ds:
            picked = closest_to_std_obj_id(fp, slit_id, target_spat,
                                           max_distance=tol_constrained)
            if picked is not None:
                sp, oid = picked
                rows.append((fp, oid))
                spats.append(sp)
        chan_state[chan] = {
            'rows': rows,
            'picked_spat': int(np.median(spats)) if spats else None,
            'target_spat': target_spat,
            'acquisition': acquisition,
            'ad_pix': ad_pix.get(chan),
            'detection_pass': 'A' if rows else None,
        }
    return chan_state, acquisition, ad_pix


def _spec2d_path_for_spec1d(spec1d: Path) -> Path:
    """Map ``spec1d_*.fits`` -> ``spec2d_*.fits`` in the same Science
    dir.  PypeIt names them with matching prefixes."""
    return spec1d.parent / spec1d.name.replace('spec1d_', 'spec2d_', 1)


def _build_coadd2d_input_file(spec2d_paths: list[Path], channel: str,
                              out_path: Path) -> None:
    """Write a ``.coadd2d`` input file for ``pypeit_coadd_2dspec`` for
    back-to-back NGPS exposures (no spatial offsets, identical wave
    solution, equal-weighted)."""
    with out_path.open('w') as f:
        f.write('[rdx]\n')
        f.write(f'  spectrograph = p200_ngps_{channel}\n')
        f.write('  detnum = 1\n')
        f.write('\nspec2d read\n')
        f.write('  filename\n')
        for p in spec2d_paths:
            f.write(f'  {p}\n')
        f.write('spec2d end\n')


def coadd2d_per_target_channel(target: str, channel: str,
                               spec1ds: list[Path],
                               sens_path: Path,
                               out_dir: Path, log_to: Path,
                               force: bool = False) -> Path | None:
    """Run ``pypeit_coadd_2dspec`` on the spec2d files corresponding to
    one (target, channel), then ``pypeit_flux_calib`` on the resulting
    coadd1d so the output spec1d carries OPT_FLAM.  Returns the
    flux-cal'd spec1d path inside ``Science_coadd/`` or ``None`` on
    failure.

    For NGPS this is a single OPT extraction on the per-pixel ivar-
    weighted-stacked 2D image (back-to-back exposures with identical
    setup, so no spatial alignment is needed).  Robust at low per-frame
    SNR where per-frame OPT bspline fits would be unstable -- the
    bspline fit happens once on the higher-SNR combined image."""
    spec2d_paths = [_spec2d_path_for_spec1d(s) for s in spec1ds]
    spec2d_paths = [p for p in spec2d_paths if p.exists()]
    if not spec2d_paths:
        print(f'  [coadd2d {target} {channel}] no spec2d files',
              file=sys.stderr)
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    basename = f'{target}_{channel.upper()}'
    coadd2d_file = out_dir / f'{basename}.coadd2d'
    sci_coadd_dir = out_dir / 'Science_coadd'
    spec1d_out = sci_coadd_dir / f'spec1d_{basename}.fits'
    # Cache hit only if BOTH the spec1d exists AND it's been flux-cal'd
    if spec1d_out.exists() and not force:
        try:
            with fits.open(spec1d_out) as h:
                fluxed = any('OPT_FLAM' in hdu.data.dtype.names
                             for hdu in h[1:]
                             if hdu.name.startswith('SPAT')
                             and hasattr(hdu.data, 'dtype'))
        except Exception:
            fluxed = False
        if fluxed:
            return spec1d_out

    _build_coadd2d_input_file(spec2d_paths, channel, coadd2d_file)
    # Pre-create the QA/PNGs dir so pypeit's mkdir (without exist_ok)
    # is harmless; serialise the subprocess so concurrent invocations
    # do not race on directory creation. Belt and suspenders.
    qa_pngs = out_dir / 'QA_coadd' / 'PNGs'
    qa_pngs.mkdir(parents=True, exist_ok=True)
    try:
        with _COADD2D_PYPEIT_LOCK:
            run([pypeit_cli('pypeit_coadd_2dspec'), coadd2d_file.name,
                 '--basename', basename],
                cwd=out_dir, log_to=log_to)
    except subprocess.CalledProcessError as e:
        print(f'  [coadd2d {target} {channel}] pypeit_coadd_2dspec '
              f'failed: {e}', file=sys.stderr)
        return None
    if not spec1d_out.exists():
        print(f'  [coadd2d {target} {channel}] expected output {spec1d_out} '
              f'not produced', file=sys.stderr)
        return None
    # Apply flux calibration to add OPT_FLAM
    flux_cfg = sci_coadd_dir / f'_coadd2d_flux_{basename}.flux'
    with flux_cfg.open('w') as f:
        f.write('flux read\n')
        f.write('     filename | sensfile\n')
        f.write(f'  {spec1d_out.name} | {sens_path}\n')
        f.write('flux end\n')
    try:
        run([pypeit_cli('pypeit_flux_calib'), flux_cfg.name],
            cwd=sci_coadd_dir, log_to=log_to)
    except subprocess.CalledProcessError as e:
        print(f'  [coadd2d {target} {channel}] pypeit_flux_calib '
              f'failed: {e}', file=sys.stderr)
        return None
    return spec1d_out


def _coadd2d_to_onespec(coadd2d_spec1d: Path,
                       slit_id: int,
                       target_spat: int,
                       out_onespec: Path,
                       max_distance: int = 30) -> int | None:
    """Pick the SpecObj on ``slit_id`` closest to ``target_spat`` from
    a coadd2d-output spec1d, and write it as a OneSpec
    (wave/flux/ivar/mask/sigma) file at ``out_onespec`` so the
    existing telluric+merge stage can ingest it via ``load_1d``.

    Returns the picked SPAT or None if nothing close enough on the
    requested slit."""
    picked = closest_to_std_obj_id(coadd2d_spec1d, slit_id, target_spat,
                                   max_distance=max_distance)
    if picked is None:
        return None
    sp, oid = picked
    with fits.open(coadd2d_spec1d, memmap=False) as h:
        prim_hdr = h[0].header.copy()
        d = h[oid].data
        cols = d.dtype.names
    wave = np.asarray(d['OPT_WAVE'], float)
    if 'OPT_FLAM' not in cols:
        return None
    flam = np.asarray(d['OPT_FLAM'], float)
    ivar = np.asarray(d['OPT_FLAM_IVAR'], float)
    mask = (np.asarray(d['OPT_MASK'], bool)
            if 'OPT_MASK' in cols else np.ones_like(wave, bool))
    keep = (wave > 100) & np.isfinite(wave)
    wave, flam, ivar, mask = wave[keep], flam[keep], ivar[keep], mask[keep]
    order = np.argsort(wave)
    wave, flam, ivar, mask = wave[order], flam[order], ivar[order], mask[order]
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.inf)
    columns = [
        fits.Column(name='wave',  format='D', array=wave),
        fits.Column(name='flux',  format='D', array=flam),
        fits.Column(name='ivar',  format='D', array=ivar),
        fits.Column(name='mask',  format='L', array=mask),
        fits.Column(name='sigma', format='D', array=sigma),
    ]
    tbl = fits.BinTableHDU.from_columns(columns)
    primary = fits.PrimaryHDU(header=prim_hdr)
    primary.header['COADDMTH'] = ('2d',
                                  'pypeit_coadd_2dspec on stacked spec2d')
    fits.HDUList([primary, tbl]).writeto(out_onespec, overwrite=True)
    return sp


def coadd_std_per_channel(target: str, channel: str,
                          spec1ds: list[Path],
                          out_dir: Path, log_to: Path,
                          slit_id: int,
                          force: bool = False) -> Path | None:
    """Coadd-1d for the standard star.  The std's central slit was
    identified upstream via ``identify_std_slit_and_spat`` (= the slit
    with the brightest SpecObj on the std's first spec1d).  For the
    coadd, every frame contributes the brightest SpecObj on that same
    slit_id -- never picking from side slits, never re-deriving
    "central" from a single frame's slit list."""
    rows = []
    for fp in spec1ds:
        on_slit = list_specobjs_on_slit(fp, slit_id)
        if not on_slit:
            continue
        # Brightest SpecObj on the std's slit
        try:
            with fits.open(fp, memmap=False) as h:
                best, best_metric = None, -np.inf
                for sp, sl, name in on_slit:
                    metric = _specobj_brightness(h[name])
                    if metric > best_metric:
                        best_metric = metric
                        best = name
            if best:
                rows.append((fp, best))
        except Exception:
            continue
    return coadd_from_rows(target, channel, rows, out_dir, log_to, force=force)


# =====================================================================
# Airmass + CALSPEC + per-channel 1D loaders
# =====================================================================

def airmass_from_spec1d(spec1d: Path) -> float | None:
    try:
        with fits.open(spec1d) as h:
            am = h[0].header.get('AIRMASS')
            return float(am) if am is not None else None
    except Exception:
        return None


def _to_float(v) -> float | None:
    if v is None or v == '':
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _angle_to_deg(v, unit_str: str) -> float | None:
    """Best-effort conversion of an RA/DEC FITS value to decimal degrees.
    Accepts a numeric value (assumed already in degrees) or a sexagesimal
    string parsed by astropy.coordinates.Angle with the given unit
    ('hourangle' for RA, 'deg' for Dec)."""
    if v is None or v == '':
        return None
    f = _to_float(v)
    if f is not None:
        return f
    try:
        from astropy.coordinates import Angle
        import astropy.units as u
        unit = u.hourangle if unit_str == 'hourangle' else u.deg
        return float(Angle(str(v), unit=unit).deg)
    except Exception:
        return None


def _raw_fits_for_spec1d(spec1d: Path) -> Path | None:
    """Locate the raw NGPS FITS that produced this spec1d.  spec1d
    filename is ``spec1d_ngps_<YYMMDD>_<FRAME>-<TARGET>_NGPS_<CHAN>_*.fits``;
    raw is at ``<work>/<DATE>/raw/ngps_<YYMMDD>_<FRAME>.fits``.
    Walks parents until a sibling ``raw/`` containing the file is found.
    Used to recover header keywords (notably ``CASANGLE`` for slit PA)
    that NGPS does not propagate into spec1d."""
    m = re.search(r'spec1d_ngps_(\d+)_(\d+)-', spec1d.name)
    if not m:
        return None
    yymmdd, frame = m.groups()
    for parent in spec1d.parents:
        candidate = parent / 'raw' / f'ngps_{yymmdd}_{frame}.fits'
        if candidate.exists():
            return candidate
    return None


def obs_geometry_from_spec1d(spec1d: Path) -> dict:
    """Pull RA, DEC, MJD, position-angle, airmass from the spec1d primary
    header, falling back to the raw NGPS FITS for any field that the
    spectrograph metadata does not propagate (notably PA, which NGPS
    keeps in ``CASANGLE`` in raw and does not copy into spec1d).

    Best-effort: any field that is missing or unparseable returns None.
    Used to feed ``ngps_pipeline.trace_predict.predict_offset`` so
    missing-channel SPATs can be predicted from the atmospheric-
    dispersion model + the detected offsets in sibling channels."""
    out = {'ra_deg': None, 'dec_deg': None, 'mjd': None,
           'pa_deg': None, 'airmass': None}
    try:
        with fits.open(spec1d) as h:
            hdr = h[0].header
        out['ra_deg']  = _angle_to_deg(hdr.get('RA'),  'hourangle')
        out['dec_deg'] = _angle_to_deg(hdr.get('DEC'), 'deg')
        out['mjd']     = _to_float(hdr.get('MJD') or hdr.get('MJD-OBS'))
        out['airmass'] = _to_float(hdr.get('AIRMASS'))
        for k in ('CASSANG', 'POSANG', 'PA', 'INSTPA', 'ROTPOSN', 'CASANGLE'):
            v = _to_float(hdr.get(k))
            if v is not None:
                out['pa_deg'] = v
                break
    except Exception:
        pass

    if any(out[k] is None for k in
            ('pa_deg', 'ra_deg', 'dec_deg', 'mjd', 'airmass')):
        raw = _raw_fits_for_spec1d(spec1d)
        if raw is not None:
            try:
                with fits.open(raw) as h:
                    rhdr = h[0].header
                if out['pa_deg'] is None:
                    out['pa_deg'] = _to_float(rhdr.get('CASANGLE'))
                if out['ra_deg'] is None:
                    out['ra_deg'] = _angle_to_deg(
                        rhdr.get('TELRA') or rhdr.get('RA'), 'hourangle')
                if out['dec_deg'] is None:
                    out['dec_deg'] = _angle_to_deg(
                        rhdr.get('TELDEC') or rhdr.get('DEC'), 'deg')
                if out['mjd'] is None:
                    out['mjd'] = _to_float(
                        rhdr.get('MJD') or rhdr.get('MJD-OBS'))
                if out['airmass'] is None:
                    out['airmass'] = _to_float(rhdr.get('AIRMASS'))
            except Exception:
                pass
    return out


def _frame_from_spec1d(spec1d: Path) -> int | None:
    """Extract the frame number from a spec1d filename
    (``spec1d_ngps_<YYMMDD>_<FRAME>-...``)."""
    m = re.search(r'spec1d_ngps_\d+_(\d+)-', spec1d.name)
    return int(m.group(1)) if m else None


def write_trace_history(work_subdir: Path, records: list[dict]) -> Path:
    """Write the night's trace-detection records to
    ``<work_subdir>/trace_history.jsonl``.  One JSON record per line,
    one record per (target, channel).  Re-running finalize replaces
    the file (idempotent).

    Cross-night statistics can be built by concatenating these files;
    schema is stable across nights so a downstream aggregator can
    learn per-channel std-relative offsets and their airmass / PA
    behavior over time, which the prediction model can then use to
    reach near-100% extraction success when acquisition was nominal."""
    out = work_subdir / 'trace_history.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        for rec in records:
            f.write(json.dumps(rec, default=str) + '\n')
    return out


def find_sens_for_std_spec1d(std_spec1d: Path) -> Path | None:
    """The pypeit_sensfunc output sits next to its input std spec1d
    in the same Science/ dir, with the ``sens_`` prefix.  Returns the
    path or None if not found."""
    sens = std_spec1d.parent / f'sens_{std_spec1d.name}'
    return sens if sens.exists() else None


def load_calspec_truth_from_sens(sens_path: Path
                                 ) -> tuple[np.ndarray, np.ndarray]:
    """Read the CALSPEC truth flux for the std star directly from the
    pypeit-produced sens_*.fits file.

    PypeIt's sensfunc machinery already loads the appropriate CALSPEC
    reference for the standard, interpolates it onto the std
    observation's wavelength grid, and stores it as the
    ``SENS_STD_MODEL_FLAM`` column (with wavelengths in
    ``SENS_FLUXED_STD_WAVE``) -- in pypeit's ``1e-17 erg/s/cm^2/A``
    units, exactly the same as the external CALSPEC FITS files would
    give after unit scaling.  Reusing this column makes
    ``ngps_pipeline`` self-contained: no external CALSPEC directory
    is required at all.

    Returns ``(wave, flam)`` arrays (both with the trailing zero-pad
    pypeit emits trimmed)."""
    with fits.open(sens_path, memmap=False) as h:
        d = h['SENS'].data
        wave = np.asarray(d['SENS_FLUXED_STD_WAVE'][0], float)
        flam = np.asarray(d['SENS_STD_MODEL_FLAM'][0], float)
    keep = (wave > 100) & np.isfinite(wave) & np.isfinite(flam) & (flam > 0)
    return wave[keep], flam[keep]


def load_1d(p: Path) -> dict:
    """Load a per-channel coadd1d output.  Returns dict with sorted
    wave + flux/ivar/mask/sigma arrays.  Drops the trailing zero-
    wavelength padding that pypeit_coadd_1dspec emits."""
    with fits.open(p) as h:
        d = h[1].data
        cols = list(d.dtype.names)
        wave = np.asarray(d['wave'], dtype=float)
        flux = np.asarray(d['flux'], dtype=float)
        ivar = np.asarray(d['ivar'], dtype=float)
        mask = np.asarray(d['mask'], dtype=bool)
        if 'sigma' in cols:
            sigma = np.asarray(d['sigma'], dtype=float)
        else:
            with np.errstate(invalid='ignore', divide='ignore'):
                sigma = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.inf)
        prim_hdr = h[0].header.copy()
    keep = (wave > 100) & np.isfinite(wave)
    wave, flux, ivar, mask, sigma = (wave[keep], flux[keep], ivar[keep],
                                      mask[keep], sigma[keep])
    order = np.argsort(wave)
    return dict(wave=wave[order], flux=flux[order], ivar=ivar[order],
                mask=mask[order], sigma=sigma[order], hdr=prim_hdr)


# =====================================================================
# Empirical telluric per channel
# =====================================================================

def _continuum_fit(w: np.ndarray, R: np.ndarray, channel: str
                   ) -> np.ndarray:
    """Bin-median + cubic spline through out-of-window, out-of-Balmer
    points to define the (sensfunc-residual + stellar continuum) ratio
    R(lambda).  T = R / continuum is then the dimensionless empirical
    transmission, free of unit conversions and stellar continuum."""
    bad = np.zeros_like(w, dtype=bool)
    for lo, hi in TELLURIC_WINDOWS.get(channel, []):
        bad |= (w >= lo) & (w <= hi)
    for lo, hi in STELLAR_LINES:
        bad |= (w >= lo) & (w <= hi)
    cont_pix = np.isfinite(R) & (R > 0) & ~bad
    if cont_pix.sum() < 30:
        raise RuntimeError(f'[{channel}] not enough continuum pixels')

    # Adaptive bin width: keep ~30+ points per bin, but not finer than
    # ~50 A so we don't follow telluric line wings.
    span = w.max() - w.min()
    n_bins = max(8, min(60, cont_pix.sum() // 30))
    bin_width = max(50.0, span / n_bins)
    bins = np.arange(w.min(), w.max() + bin_width, bin_width)
    bx, by = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = cont_pix & (w >= lo) & (w < hi)
        if m.sum() >= 10:
            bx.append(0.5 * (lo + hi))
            by.append(np.nanmedian(R[m]))
    bx = np.asarray(bx)
    by = np.asarray(by)
    if len(bx) < 4:
        raise RuntimeError(f'[{channel}] continuum binning empty')
    # Spline degree adaptive to point count.
    from scipy.interpolate import UnivariateSpline
    k = min(3, len(bx) - 1)
    spl = UnivariateSpline(bx, by, k=k, s=0)
    cont = spl(w)
    # Avoid extrapolation blowup beyond bin range.
    cont = np.where(w < bx[0], by[0], cont)
    cont = np.where(w > bx[-1], by[-1], cont)
    return cont


def empirical_T_per_channel(std_1d: Path, sens_path: Path,
                            channel: str
                            ) -> tuple[np.ndarray, np.ndarray]:
    """T_chan(lambda) for one channel, normalized by out-of-window
    continuum fit so unit-conversion factors cancel.  Returns sorted
    wave + T (T = 1 outside this channel's telluric windows)."""
    s = load_1d(std_1d)
    w = s['wave']
    f = np.where(s['mask'] & (s['flux'] > 0), s['flux'], np.nan)

    w_cal, f_cal = load_calspec_truth_from_sens(sens_path)
    if not w_cal.size:
        raise RuntimeError(f'CALSPEC truth unreadable from sens: {sens_path}')
    cal = np.interp(w, w_cal, f_cal, left=np.nan, right=np.nan)

    with np.errstate(invalid='ignore', divide='ignore'):
        R = f / cal
    R = np.where(np.isfinite(R) & (R > 0), R, np.nan)

    # If this channel has no telluric windows defined, T = 1 everywhere.
    if not TELLURIC_WINDOWS.get(channel):
        return w, np.ones_like(w)

    cont = _continuum_fit(w, R, channel)
    with np.errstate(invalid='ignore', divide='ignore'):
        T_raw = R / cont
    T_raw = np.where(np.isfinite(T_raw) & (T_raw > 0) & (T_raw < 1.5),
                     T_raw, np.nan)

    # No smoothing: per-channel data is already clean (regular linear
    # sampling, no inter-channel aliasing), and the std and science
    # share an exact wavecal so the fine A-band line structure cancels
    # pixel-by-pixel in the division.  An empirical sweep over kernel
    # sizes 1/3/5/7/9 showed monotonically increasing RMS in the
    # corrected A-band as the kernel widens, confirming smoothing only
    # blurs T and degrades the cancellation.
    T_smooth = T_raw

    in_window = np.zeros_like(w, dtype=bool)
    for lo, hi in TELLURIC_WINDOWS.get(channel, []):
        in_window |= (w >= lo) & (w <= hi)

    T = np.ones_like(w)
    valid = in_window & np.isfinite(T_smooth)
    T[valid] = T_smooth[valid]
    # NB: an earlier version raised clip lo to 0.3 to gain ~1.4pp on
    # the i-band A-band post-tellfit residual, but this fails the r
    # sanity check (clip_lo=0.3 truncates legitimate corrections in
    # r's much shallower B-band/A-band telluric features and the r
    # tellfit sweep flagged it as a regression).  Keeping clip_lo at
    # the conservative 0.05 default; per-channel tuning of clip_lo is
    # an option for the future but not justified by the current data.
    T = np.clip(T, 0.05, 1.0)
    return w, T


# =====================================================================
# Apply per-channel correction
# =====================================================================

def apply_correction(sci_1d: Path, w_T: np.ndarray, T: np.ndarray,
                     ratio: float, out: Path) -> Path:
    """Apply T**ratio to the per-channel sci 1D, write to ``out``."""
    s = load_1d(sci_1d)
    T_on_sci = np.interp(s['wave'], w_T, T, left=1.0, right=1.0)
    T_scaled = np.power(np.clip(T_on_sci, 1e-3, 1.0), ratio)
    f_corr = s['flux'] / T_scaled
    iv_corr = s['ivar'] * np.square(T_scaled)
    sg_corr = s['sigma'] / T_scaled

    cols = [
        fits.Column(name='wave',     format='D', array=s['wave']),
        fits.Column(name='flux',     format='D', array=f_corr),
        fits.Column(name='ivar',     format='D', array=iv_corr),
        fits.Column(name='mask',     format='L', array=s['mask']),
        fits.Column(name='sigma',    format='D', array=sg_corr),
        fits.Column(name='telluric', format='D', array=T_scaled),
    ]
    tbl = fits.BinTableHDU.from_columns(cols)
    hdr = s['hdr']
    hdr['TELLAIRR'] = (ratio, 'tellcor: airmass_sci / airmass_std')
    fits.HDUList([fits.PrimaryHDU(header=hdr), tbl]).writeto(
        out, overwrite=True)
    return out


# =====================================================================
# Custom inverse-variance multi-channel merge
# =====================================================================

# Channel wavelength coverage limits (Angstrom).  These are the
# nominal NGPS spectral ranges per channel; the actual per-channel
# coadd1d output may be slightly different but always contained in
# these.  Overlap mid-points (geometric average of the two channels'
# bounds at their shared edge) are used to switch from "single-
# channel" to "overlap" regions.
CHANNEL_RANGES = {
    'u': (3050.0, 4430.0),
    'g': (4250.0, 5959.0),
    'r': (5620.0, 7950.0),
    'i': (7530.0, 10460.0),
}

# Final-spectrum wavelength bounds (Angstrom) for the multi-channel
# merge.  Matches the Fritz/matlab DRP cut so pypeit and Fritz outputs
# share an identical x-axis for comparison and downstream consumers
# don't have to re-clip.  The merged spectrum has very little useful
# signal outside this range (U blue extreme has poor sensfunc, I red
# extreme is mostly read-noise-limited).
MERGED_CLIP_LO = 3241.0
MERGED_CLIP_HI = 10234.0


def merge_corrected(per_chan_files: dict[str, Path], out: Path,
                    ) -> Path:
    """Multi-channel merge.  Resampling rule: in every overlap between
    a bluer (higher-R, finer-sampled) and a redder (lower-R, coarser-
    sampled) channel, we resample the BLUER channel onto the redder
    channel's native grid and inverse-variance combine.  Never the
    other way: upsampling a coarse channel to a finer grid would
    invent resolution that isn't in the data and produce correlated
    noise.

    Each output pixel uses exactly ONE channel's native grid:
        [U_lo, G_lo]   : U native (U-only)
        [G_lo, R_lo]   : G native; in the U/G overlap U is resampled
                          onto G and ivar-combined with G
        [R_lo, I_lo]   : R native; G resampled in G/R overlap
        [R_lo, I_hi]   : I native; R resampled in R/I overlap (and in
                          I-only region above R_hi only I contributes)
    """
    chans: dict[str, dict] = {}
    for chan, fp in per_chan_files.items():
        d = load_1d(fp)
        iv = np.where(d['mask'] & (d['ivar'] > 0), d['ivar'], 0.0)
        order = np.argsort(d['wave'])
        w = d['wave'][order]
        chans[chan] = dict(
            wave=w,
            flux=d['flux'][order],
            ivar=iv[order],
            hdr=d['hdr'],
            native_dwave=float(np.median(np.diff(w))) if len(w) > 1
                         else 1.0,
        )
    if not chans:
        raise RuntimeError('no per-channel files to merge')

    chan_order = sorted(chans.keys(),
                        key=lambda c: CHANNEL_RANGES[c][0])

    # Per channel, the OUTPUT region of that channel's native grid is
    # [own_lo, next_lo] where next_lo is the next-redder channel's
    # lower bound (or the channel's upper bound for the reddest one).
    # Within that region, in the overlap with the bluer channel, the
    # bluer channel's flux+ivar is interpolated onto our native grid
    # and ivar-combined with ours.
    segs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i, chan in enumerate(chan_order):
        c_lo, c_hi = CHANNEL_RANGES[chan]
        if i + 1 < len(chan_order):
            nxt = chan_order[i + 1]
            region_hi = CHANNEL_RANGES[nxt][0]
        else:
            region_hi = c_hi
        region_lo = c_lo
        # If a bluer channel exists, the overlap with us starts at our
        # c_lo and extends to the bluer channel's c_hi (its upper bound).
        if i > 0:
            prev = chan_order[i - 1]
            prev_lo, prev_hi = CHANNEL_RANGES[prev]
            overlap_with_prev = (max(c_lo, prev_lo), min(region_hi, prev_hi))
        else:
            overlap_with_prev = (0.0, 0.0)

        c = chans[chan]
        sel = (c['wave'] >= region_lo) & (c['wave'] < region_hi)
        if not sel.any():
            continue
        own_w = c['wave'][sel].copy()
        own_f = c['flux'][sel].copy()
        own_iv = c['ivar'][sel].copy()

        # Resample bluer (previous) channel onto our native grid in
        # the overlap region with prev, ivar-combine.
        ov_lo, ov_hi = overlap_with_prev
        if ov_hi > ov_lo:
            ov_mask = (own_w >= ov_lo) & (own_w < ov_hi)
            if ov_mask.any() and i > 0:
                cp = chans[chan_order[i - 1]]
                f_p = np.interp(own_w[ov_mask], cp['wave'], cp['flux'],
                                 left=np.nan, right=np.nan)
                iv_p = np.interp(own_w[ov_mask], cp['wave'], cp['ivar'],
                                  left=0.0, right=0.0)
                iv_p = np.where(np.isfinite(f_p), iv_p, 0.0)
                f_p = np.where(np.isfinite(f_p), f_p, 0.0)
                f_self = own_f[ov_mask]
                iv_self = own_iv[ov_mask]
                sum_iv = iv_self + iv_p
                with np.errstate(invalid='ignore', divide='ignore'):
                    f_combo = np.where(
                        sum_iv > 0,
                        (f_self * iv_self + f_p * iv_p) / sum_iv,
                        f_self,
                    )
                own_f[ov_mask] = f_combo
                own_iv[ov_mask] = sum_iv
        segs.append((own_w, own_f, own_iv))

    if not segs:
        raise RuntimeError('no output segments')

    waves = np.concatenate([s[0] for s in segs])
    fluxes = np.concatenate([s[1] for s in segs])
    ivars = np.concatenate([s[2] for s in segs])
    # Sort just in case (segments are built in wave order, but be safe)
    order = np.argsort(waves)
    waves, fluxes, ivars = waves[order], fluxes[order], ivars[order]
    # Clip to the Fritz/matlab DRP wavelength range so the merged
    # spectrum drops in as a like-for-like replacement for the
    # MATLAB-DRP product on Fritz.
    keep = (waves >= MERGED_CLIP_LO) & (waves <= MERGED_CLIP_HI)
    waves, fluxes, ivars = waves[keep], fluxes[keep], ivars[keep]
    masks = ivars > 0
    with np.errstate(invalid='ignore', divide='ignore'):
        sigmas = np.where(ivars > 0, 1.0 / np.sqrt(ivars), np.inf)
    # Replace zero-flux pixels (no contributing channel) with NaN-like
    # but FITS-friendly value
    fluxes = np.where(masks, fluxes, 0.0)

    cols = [
        fits.Column(name='wave',  format='D', array=waves),
        fits.Column(name='flux',  format='D', array=fluxes),
        fits.Column(name='ivar',  format='D', array=ivars),
        fits.Column(name='mask',  format='L', array=masks),
        fits.Column(name='sigma', format='D', array=sigmas),
    ]
    tbl = fits.BinTableHDU.from_columns(cols)
    first_hdr = next(iter(chans.values()))['hdr']
    prim_hdr = first_hdr.copy()
    prim_hdr['NCHAN'] = (len(chans),
                          'channels merged into this spectrum')
    prim_hdr['MERGEMTH'] = ('native+overlap-avg',
                             'native sampling per channel; '
                             'overlap=ivar-avg of both at avg dwave')
    fits.HDUList([fits.PrimaryHDU(header=prim_hdr), tbl]).writeto(
        out, overwrite=True)
    return out


# =====================================================================
# Top-level orchestration
# =====================================================================

def find_std_target(targets_to_chans: dict) -> str | None:
    """Pick the standard-star target name (Feige*, BD*, G191*) from
    the discovered per-channel targets."""
    for tgt in targets_to_chans:
        low = tgt.lower()
        for stub in ('feige', 'bd+', 'bd28', 'bd25', 'g191', 'g158'):
            if stub in low:
                return tgt
    return None




# Half-width (binned spatial pixels) of the window in which the
# night-averaged spatial profile is sampled around each detection's
# centroid SPAT.  ~20 pix at binspat=2 = ±10 arcsec of slit length;
# the slicer central slice profile FWHM is ~3-6 binned pix so this
# captures the wings several FWHM out without leaking into adjacent
# slices.
_PROFILE_HALF_WIDTH_PIX = 20


def _extract_profile_from_detection(spec2d_path: Path, slit_id: int,
                                    picked_spat: float,
                                    half_width: int = _PROFILE_HALF_WIDTH_PIX
                                    ) -> np.ndarray | None:
    """Sample the cross-dispersion profile at one detection's
    centroid.  Centers the window on ``picked_spat``, normalizes each
    spec-row's flux to sum 1 within the window, and returns the
    median-across-rows 1D profile (length ``2*half_width+1``).

    Used to build per-channel night-averaged profiles for use as
    ``oprof`` in Pass E's ``extract_optimal`` call -- much more
    faithful than a Gaussian, since the slicer central-slice profile
    has non-Gaussian wings."""
    try:
        from pypeit.spec2dobj import Spec2DObj
    except ImportError:
        return None
    try:
        spec2d = Spec2DObj.from_file(str(spec2d_path), 'DET01',
                                     chk_version=False)
    except Exception:
        return None
    sciimg = np.asarray(spec2d.sciimg, dtype=float)
    skymodel = np.asarray(spec2d.skymodel, dtype=float)
    bpmmask = np.asarray(spec2d.bpmmask.mask, dtype=int)
    imgminsky = sciimg - skymodel
    n_spec, n_spat = sciimg.shape
    sp = int(round(picked_spat))
    lo = sp - half_width
    hi = sp + half_width + 1
    if lo < 0 or hi > n_spat:
        return None
    cross = imgminsky[:, lo:hi]
    cross_mask = (bpmmask[:, lo:hi] == 0)
    cross = np.where(cross_mask, cross, np.nan)
    row_sums = np.nansum(np.where(cross > 0, cross, 0), axis=1)
    good = (row_sums > 0) & np.isfinite(row_sums)
    if not good.any():
        return None
    norm = cross[good] / row_sums[good, None]
    profile = np.nanmedian(norm, axis=0)
    s = np.nansum(profile)
    if not (np.isfinite(s) and s > 0):
        return None
    return profile / s


def _build_night_profile_per_chan(target_results: dict,
                                  std_target: str,
                                  std_per_chan_s1ds: dict[str, list[Path]],
                                  std_spat_per_chan: dict[str, int],
                                  std_slit_per_chan: dict[str, int],
                                  by_target: dict,
                                  ) -> dict[str, np.ndarray]:
    """Build a per-channel average cross-dispersion spatial profile
    from the std + every Pass A science detection this night.  Each
    contribution is normalized then median-stacked, giving a low-noise
    profile that captures the slicer central-slice's actual shape
    (non-Gaussian wings, slight asymmetry, etc.) instead of falling
    back to a Gaussian.

    Returns ``{channel: profile_1d}`` where each profile_1d has length
    ``2*_PROFILE_HALF_WIDTH_PIX + 1`` and sums to 1."""
    detections: dict[str, list[tuple[Path, float]]] = defaultdict(list)
    for chan, s1ds in std_per_chan_s1ds.items():
        spat = std_spat_per_chan.get(chan)
        if spat is None:
            continue
        for s1d in s1ds:
            s2d = (s1d.parent
                   / s1d.name.replace('spec1d_', 'spec2d_', 1))
            if s2d.exists():
                detections[chan].append((s2d, float(spat)))
    for target, res in target_results.items():
        if target == std_target or not res.get('merged'):
            continue
        chan_map = by_target.get(target, {})
        for r in res.get('records', []):
            if r.get('detection_pass') != 'A':
                continue
            ch = r['channel']
            ds = r.get('detected_spat')
            if ds is None or ch not in chan_map:
                continue
            for s1d in chan_map[ch]:
                s2d = (s1d.parent
                       / s1d.name.replace('spec1d_', 'spec2d_', 1))
                if s2d.exists():
                    detections[ch].append((s2d, float(ds)))

    profiles: dict[str, np.ndarray] = {}
    for ch, det_list in detections.items():
        contribs = []
        for s2d_path, picked_spat in det_list:
            p = _extract_profile_from_detection(s2d_path,
                                                std_slit_per_chan.get(ch, -1),
                                                picked_spat)
            if p is not None:
                contribs.append(p)
        if not contribs:
            continue
        arr = np.asarray(contribs)
        med = np.nanmedian(arr, axis=0)
        s = np.nansum(med)
        if np.isfinite(s) and s > 0:
            profiles[ch] = med / s
            print(f'  [profile {ch}] from {len(contribs)} detections; '
                  f'FWHM ~ {_profile_fwhm_pix(profiles[ch]):.1f} pix',
                  flush=True)
    return profiles


def _profile_fwhm_pix(profile_1d: np.ndarray) -> float:
    """Estimate FWHM (in pixels) of a 1D profile from its half-max
    crossings.  Used for log diagnostics."""
    p = np.asarray(profile_1d, float)
    if p.max() <= 0:
        return float('nan')
    half = p.max() / 2.0
    above = np.where(p >= half)[0]
    if above.size < 2:
        return float('nan')
    return float(above[-1] - above[0] + 1)


def _pass_e_extract_one_frame(spec2d_path: Path, slit_id: int,
                              target_spat: float,
                              profile_1d: np.ndarray | None,
                              fwhm_pix: float,
                              sens_path: Path, exptime: float,
                              airmass: float
                              ) -> tuple[np.ndarray, np.ndarray,
                                         np.ndarray, np.ndarray] | None:
    """OPT extraction of a single spec2d at a manually-specified SPAT,
    using pypeit's ``extract_optimal`` API directly (no run_pypeit
    re-run).  Applies the per-channel sensfunc to convert counts to
    flam, and the Palomar extinction model with the frame's airmass.

    The object profile (``oprof`` argument to ``extract_optimal``) is
    built from the night-averaged 1D cross-dispersion profile in
    ``profile_1d`` if provided, shifted to ``target_spat``.  Falling
    back to a Gaussian of width ``fwhm_pix`` if ``profile_1d`` is
    None.  Using the night-averaged profile (per
    ``_build_night_profile_per_chan``) captures the slicer central-
    slice's non-Gaussian shape, which the bright std and high-SNR
    science targets jointly nail down to better than ~1% per pixel
    in the wings -- much more faithful than a Gaussian.

    Returns ``(wave, flam, flam_ivar, gpm)`` or ``None`` on failure.
    Uses pypeit's ``Nlam_to_Flam`` for the zeropoint conversion so
    the resulting flam is on the same scale as the rest of the
    pypeit-flux-cal'd spec1d products."""
    try:
        from pypeit.spec2dobj import Spec2DObj
        from pypeit.core.extract import extract_optimal
        from pypeit.core.flux_calib import Nlam_to_Flam
    except ImportError as e:
        print(f'  [Pass E] pypeit imports failed: {e}', file=sys.stderr)
        return None
    try:
        spec2d = Spec2DObj.from_file(str(spec2d_path), 'DET01',
                                     chk_version=False)
    except Exception as e:
        print(f'  [Pass E] could not load spec2d {spec2d_path}: {e}',
              file=sys.stderr)
        return None

    sciimg = np.asarray(spec2d.sciimg, dtype=float)
    skymodel = np.asarray(spec2d.skymodel, dtype=float)
    ivarmodel = np.asarray(spec2d.ivarmodel, dtype=float)
    # bpmmask is an ImageBitMaskArray; ``.mask`` is the underlying int16
    # bit-encoded numpy array.  0 = good pixel.
    bpmmask = np.asarray(spec2d.bpmmask.mask, dtype=int)
    waveimg = np.asarray(spec2d.waveimg, dtype=float)
    slits = spec2d.slits
    n_spec, n_spat = sciimg.shape

    # Locate the std's slit by spat_id matching std_slit_id
    spat_id = np.asarray(slits.spat_id)
    where = np.where(spat_id == slit_id)[0]
    if len(where) == 0:
        print(f'  [Pass E] slit_id {slit_id} not found in {spec2d_path}',
              file=sys.stderr)
        return None
    sidx = int(where[0])

    # thismask: True for pixels on this slit
    slit_left = np.asarray(slits.left_init[:, sidx])
    slit_right = np.asarray(slits.right_init[:, sidx])
    spat_grid = np.arange(n_spat)
    thismask = ((spat_grid[None, :] >= slit_left[:, None]) &
                (spat_grid[None, :] < slit_right[:, None]))

    # Build oprof: night-averaged 1D profile shifted to target_spat
    # along the (constant) trace centerline, OR a Gaussian fallback.
    trace_spat = np.full(n_spec, float(target_spat))
    spat_offsets = spat_grid[None, :] - trace_spat[:, None]
    if profile_1d is not None and profile_1d.size > 1:
        half = (profile_1d.size - 1) // 2
        prof_x = np.arange(-half, half + 1).astype(float)
        oprof = np.interp(spat_offsets.ravel(), prof_x, profile_1d,
                          left=0.0, right=0.0).reshape(n_spec, n_spat)
    else:
        sigma = float(fwhm_pix) / 2.355
        oprof = np.exp(-0.5 * (spat_offsets / sigma) ** 2)
    oprof = np.where(thismask, oprof, 0.0)
    row_sums = oprof.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        oprof = np.where(row_sums > 0, oprof / row_sums, 0.0)

    imgminsky = sciimg - skymodel
    mask_good = (bpmmask == 0)
    try:
        result = extract_optimal(
            imgminsky=imgminsky, ivar=ivarmodel, mask=mask_good,
            waveimg=waveimg, skyimg=skymodel, thismask=thismask,
            oprof=oprof, box_radius=float(fwhm_pix),
            trace_spec=np.arange(n_spec, dtype=float),
            trace_spat=trace_spat,
        )
    except Exception as e:
        print(f'  [Pass E] extract_optimal failed: {e}', file=sys.stderr)
        return None
    wave, counts, counts_ivar = result[0], result[1], result[2]
    gpm = result[5] if len(result) > 5 else np.ones_like(wave, bool)

    # Wavelength-bin width per pixel for N_lam = counts / exptime / d_wave.
    d_wave = np.gradient(wave)
    d_wave = np.where(d_wave > 0, d_wave, 1.0)

    # Read sensfunc zeropoint and interpolate to our wavelength grid.
    try:
        with fits.open(sens_path, memmap=False) as h:
            sd = h['SENS'].data
            sens_wave = np.asarray(sd['SENS_WAVE'][0], float)
            zp = np.asarray(sd['SENS_ZEROPOINT_FIT'][0], float)
            zp_gpm = np.asarray(sd['SENS_ZEROPOINT_FIT_GPM'][0], bool)
    except Exception as e:
        print(f'  [Pass E] could not read sensfunc {sens_path}: {e}',
              file=sys.stderr)
        return None
    sens_ok = zp_gpm & np.isfinite(zp) & (sens_wave > 0)
    if not sens_ok.any():
        return None
    zp_interp = np.interp(wave, sens_wave[sens_ok], zp[sens_ok],
                          left=np.nan, right=np.nan)
    s_lam = Nlam_to_Flam(wave, zp_interp)

    n_lam = np.where(d_wave > 0, counts / max(exptime, 1e-9) / d_wave, 0.0)
    flam = n_lam * s_lam
    with np.errstate(invalid='ignore', divide='ignore'):
        n_lam_ivar = counts_ivar * (max(exptime, 1e-9) * d_wave) ** 2
        flam_ivar = np.where(s_lam > 0, n_lam_ivar / (s_lam * s_lam), 0.0)

    # Per-pixel Palomar extinction correction applied as airmass scaling.
    # Pypeit's apply_sensfunc applies extinction by multiplying flam by
    # 10**(0.4 * extinction * airmass).  We reuse pypeit's extinction
    # data file if available; if not, skip (the difference at airmass
    # 1.0-1.5 is < 5% at most NGPS wavelengths).
    try:
        from pypeit.data import paths as data_paths
        from pypeit.core.flux_calib import load_extinction_data
        extinct = load_extinction_data(33.3563, -116.8639,
                                       'PalomarExtinct')
        if extinct is not None:
            ext_wave = np.asarray(extinct['wave'], float)
            ext_mag = np.asarray(extinct['mag_ext'], float)
            ext_interp = np.interp(wave, ext_wave, ext_mag,
                                   left=0.0, right=0.0)
            ext_factor = 10.0 ** (0.4 * ext_interp * float(airmass))
            flam = flam * ext_factor
            with np.errstate(invalid='ignore'):
                flam_ivar = flam_ivar / (ext_factor * ext_factor)
    except Exception:
        pass  # extinction is a small correction; proceed without

    finite = (np.isfinite(flam) & np.isfinite(flam_ivar)
              & (flam_ivar > 0) & gpm)
    return wave, flam, flam_ivar, finite


def _pass_e_combine_frames(per_frame: list[tuple[np.ndarray, np.ndarray,
                                                  np.ndarray, np.ndarray]]
                           ) -> tuple[np.ndarray, np.ndarray,
                                       np.ndarray, np.ndarray] | None:
    """Inverse-variance weighted combine of per-frame extractions on
    the union wavelength grid (interpolating each frame to the
    grid).  Returns (wave, flam, flam_ivar, mask)."""
    if not per_frame:
        return None
    # Use the first frame's wavelength grid as the canonical grid.
    base_wave = per_frame[0][0]
    flams = []
    ivars = []
    for w, f, iv, gpm in per_frame:
        good = gpm & (iv > 0) & np.isfinite(f) & np.isfinite(iv)
        f_clean = np.where(good, f, np.nan)
        iv_clean = np.where(good, iv, 0.0)
        if not np.array_equal(w, base_wave):
            f_clean = np.interp(base_wave, w, f_clean,
                                left=np.nan, right=np.nan)
            iv_clean = np.interp(base_wave, w, iv_clean,
                                 left=0.0, right=0.0)
        flams.append(f_clean)
        ivars.append(iv_clean)
    flams = np.asarray(flams)
    ivars = np.asarray(ivars)
    sum_iv = np.nansum(ivars, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        flam = np.where(sum_iv > 0,
                        np.nansum(flams * ivars, axis=0) / sum_iv,
                        np.nan)
    mask = sum_iv > 0
    return base_wave, flam, sum_iv, mask


def _pass_e_write_per_chan(combined: tuple[np.ndarray, np.ndarray,
                                            np.ndarray, np.ndarray],
                           out_path: Path,
                           primary_hdr: fits.Header) -> None:
    """Write the combined Pass-E extraction as a per-channel 1D FITS
    matching the format that ``load_1d`` (and ``merge_corrected``)
    expect: HDU 1 binary table with ``wave``, ``flux``, ``ivar``,
    ``mask``, ``sigma`` columns."""
    wave, flux, ivar, mask = combined
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.inf)
    cols = [
        fits.Column(name='wave',  format='D', array=wave),
        fits.Column(name='flux',  format='D', array=flux),
        fits.Column(name='ivar',  format='D', array=ivar),
        fits.Column(name='mask',  format='L', array=mask),
        fits.Column(name='sigma', format='D', array=sigma),
    ]
    tbl = fits.BinTableHDU.from_columns(cols)
    primary = fits.PrimaryHDU(header=primary_hdr.copy())
    primary.header['PASS'] = ('E', 'manual OPT extract at predicted SPAT')
    fits.HDUList([primary, tbl]).writeto(out_path, overwrite=True)


def _pass_e_extract_via_api(outliers: list[tuple[str, float]],
                            night_median_acq: float,
                            target_results: dict,
                            std_spat_per_chan: dict[str, int],
                            std_slit_per_chan: dict[str, int],
                            by_target: dict,
                            T_per_chan: dict,
                            am_std: float,
                            out_per: Path,
                            out_merged: Path,
                            log_dir: Path,
                            work_subdir: Path,
                            night_trace_records: list,
                            std_target: str,
                            night_profile_per_chan: dict[str, np.ndarray] | None = None) -> int:
    """For each Pass D outlier target, manually OPT-extract at the
    night-median predicted SPAT using ``extract_optimal`` directly on
    each spec2d (no run_pypeit re-run).  Apply sensfunc with
    ``Nlam_to_Flam`` so the result matches the pypeit-flux-cal'd
    scale.  Re-do per-target tellcor + merge.

    Replaces the target's per-channel coadd files in ``out_per`` and
    its merged output in ``out_merged`` in-place."""
    if not outliers or not np.isfinite(night_median_acq):
        return 0
    print(f'\n[Pass E] API-based OPT re-extraction for {len(outliers)} '
          f'outlier(s) at night-median acquisition '
          f'{night_median_acq:+.2f} pix...', flush=True)

    def _process_one(target: str, dev: float) -> str | None:
        chan_map = by_target.get(target, {})
        ad_per_chan = {r['channel']: float(r.get('ad_pix') or 0.0)
                       for r in target_results[target].get('records', [])
                       if r.get('channel') is not None}
        new_per_chan: dict[str, Path] = {}
        new_airmass: dict[str, float] = {}
        # Default FWHM from sweep_extraction_all_channels.md table
        # (median central-slit AUTO finder FWHM); per channel.
        fwhm_default = {'u': 2.7, 'g': 3.5, 'r': 4.5, 'i': 5.5}

        for chan, s1ds in chan_map.items():
            sspat = std_spat_per_chan.get(chan)
            slit_id = std_slit_per_chan.get(chan)
            if sspat is None or slit_id is None or not s1ds:
                continue
            ad = ad_per_chan.get(chan, 0.0)
            target_spat = float(sspat) + ad + night_median_acq
            chan_dir = work_subdir / f'setup_{chan}'
            cfg_dirs = sorted(chan_dir.glob(f'p200_ngps_{chan}_*'))
            if not cfg_dirs:
                continue
            sci_dir = cfg_dirs[0] / 'Science'
            sens_files = sorted(sci_dir.glob('sens_*.fits'))
            if not sens_files:
                print(f'  [Pass E {target} {chan}] no sensfunc',
                      file=sys.stderr)
                continue
            sens_path = sens_files[0]

            per_frame_results = []
            for s1d in s1ds:
                s2d_name = s1d.name.replace('spec1d_', 'spec2d_', 1)
                s2d_path = sci_dir / s2d_name
                if not s2d_path.exists():
                    print(f'  [Pass E {target} {chan}] missing spec2d '
                          f'{s2d_path}', file=sys.stderr)
                    continue
                with fits.open(s1d, memmap=False) as h:
                    exptime = float(h[0].header.get('EXPTIME', 1.0))
                    airmass = float(h[0].header.get('AIRMASS', 1.0))
                profile_1d = (night_profile_per_chan.get(chan)
                              if night_profile_per_chan is not None
                              else None)
                res = _pass_e_extract_one_frame(
                    s2d_path, slit_id, target_spat,
                    profile_1d, fwhm_default.get(chan, 5.0),
                    sens_path, exptime, airmass)
                if res is not None:
                    per_frame_results.append(res)
                    new_airmass[chan] = airmass
            if not per_frame_results:
                print(f'  [Pass E {target} {chan}] no frames extracted',
                      file=sys.stderr)
                continue
            combined = _pass_e_combine_frames(per_frame_results)
            if combined is None:
                continue
            out_path = out_per / f'{target}_{chan.upper()}.fits'
            with fits.open(s1ds[0], memmap=False) as h:
                primary_hdr = h[0].header.copy()
            _pass_e_write_per_chan(combined, out_path, primary_hdr)
            new_per_chan[chan] = out_path
            print(f'  [Pass E {target} {chan}] OPT-extracted at '
                  f'SPAT={target_spat:.1f} (slit {slit_id}); '
                  f'wrote {out_path.name}', flush=True)

        if not new_per_chan:
            print(f'  [Pass E {target}] no channels recovered',
                  file=sys.stderr)
            return None

        # Re-apply telluric correction + re-merge with the new
        # per-channel files.
        am_sci = (float(np.nanmedian(list(new_airmass.values())))
                  if new_airmass else am_std)
        ratio = am_sci / am_std
        corrected: dict[str, Path] = {}
        for chan, p in new_per_chan.items():
            w_T, T = T_per_chan.get(chan, (np.array([]), np.array([])))
            if T.size == 0:
                corrected[chan] = p
                continue
            tc = p.with_name(p.stem + '_tellcorr.fits')
            apply_correction(p, w_T, T, ratio, tc)
            corrected[chan] = tc
        merged_out = out_merged / f'{target}.fits'
        merge_corrected(corrected, merged_out)
        print(f'  [Pass E {target}] re-extracted at acq='
              f'{night_median_acq:+.2f}, channels='
              f'{sorted(corrected)}, ratio={ratio:.3f} -> '
              f'{merged_out.name}', flush=True)

        # Update trace_history records for this target
        new_records = []
        for chan, s1ds in chan_map.items():
            sspat = std_spat_per_chan.get(chan)
            slit_id = std_slit_per_chan.get(chan)
            if sspat is None or slit_id is None:
                continue
            ad = ad_per_chan.get(chan, 0.0)
            t_spat = int(round(float(sspat) + ad + night_median_acq))
            geom_ch = obs_geometry_from_spec1d(s1ds[0]) if s1ds else {}
            picked_spat = t_spat if chan in new_per_chan else None
            new_records.append({
                'night': work_subdir.name,
                'target': target,
                'channel': chan,
                'frames': [_frame_from_spec1d(fp) for fp in s1ds],
                'is_std': False,
                'std_target': std_target,
                'std_spat': sspat,
                'detected_spat': picked_spat,
                'offset_pix': (float(picked_spat - sspat)
                               if picked_spat is not None else None),
                'detection_pass': 'E' if chan in new_per_chan else None,
                'target_spat': t_spat,
                'acquisition_pix': night_median_acq,
                'ad_pix': ad,
                'ra_deg': geom_ch.get('ra_deg'),
                'dec_deg': geom_ch.get('dec_deg'),
                'mjd': geom_ch.get('mjd'),
                'pa_deg': geom_ch.get('pa_deg'),
                'airmass': geom_ch.get('airmass'),
            })
        keep = [r for r in night_trace_records
                if r.get('is_std') or r.get('target') != target]
        night_trace_records[:] = keep + new_records
        return target

    n_done = 0
    with ThreadPoolExecutor(max_workers=_max_workers()) as pool:
        futs = {pool.submit(_process_one, t, d): t for t, d in outliers}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                if fut.result() is not None:
                    n_done += 1
            except Exception as exc:
                print(f'  [Pass E {t}] failed: '
                      f'{type(exc).__name__}: {exc}',
                      file=sys.stderr)
    return n_done


def _pass_d_review(target_results: dict, night_trace_records: list,
                   work_subdir: Path,
                   mad_factor: float = 3.0,
                   min_dev_pix: float = 4.0
                   ) -> tuple[float, list[tuple[str, float]]]:
    """Cross-target acquisition consistency check + outlier list.

    Acquisition (a single per-target shift in pix; intra-target
    consistency was already verified by ``constrained_pick_per_target``)
    must on a normal night cluster tightly around the night median --
    "few pixel deviation for all other targets, large deviation
    absolutely incorrect" (per the user; deviations beyond a few pix
    almost always indicate an off-pointed acquisition that landed on
    a different on-sky source, e.g. a host galaxy near the SN).

    Flag threshold: ``max(mad_factor*MAD, min_dev_pix)`` -- defaults
    3*MAD or 4 pix, whichever is larger.  No "consistent across 3+
    channels" override; the user's spec is that consistent-but-wrong
    acquisition (all channels agree on the wrong on-sky source) is
    still wrong and must be re-extracted at the night-median predicted
    SPAT (Pass E, which uses pypeit's manual extraction with the std's
    trace+profile shifted to that SPAT).

    Returns ``(night_median_acquisition, outliers)`` where outliers is
    a list of ``(target, deviation_pix)`` to be re-extracted in Pass E.
    """
    acquisitions: list[float] = []
    target_acq: dict[str, float] = {}
    target_n_detected: dict[str, int] = {}
    for t, res in target_results.items():
        acq = res.get('acquisition')
        if acq is None or not np.isfinite(acq):
            continue
        n_det = sum(1 for r in res['records']
                    if r['detection_pass'] is not None)
        if n_det == 0:
            continue
        acquisitions.append(acq)
        target_acq[t] = acq
        target_n_detected[t] = n_det

    if len(acquisitions) < 3:
        # Not enough targets to compute a meaningful distribution.
        return float('nan'), []
    arr = np.asarray(acquisitions)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) or 0.5
    threshold = max(mad_factor * mad, min_dev_pix)
    print(f'\n[Pass D / cross-target acquisition stats] '
          f'night median acquisition = {med:+.2f} pix, MAD = {mad:.2f} pix; '
          f'flag threshold = {threshold:.1f} pix '
          f'({len(acquisitions)} targets)', flush=True)
    outliers: list[tuple[str, float]] = []
    for t, acq in sorted(target_acq.items()):
        dev = acq - med
        if abs(dev) <= threshold:
            continue
        n_det = target_n_detected[t]
        outliers.append((t, dev))
        print(f'  OUTLIER {t}: acquisition={acq:+.2f} pix '
              f'(deviates {dev:+.2f} from night median {med:+.2f}; '
              f'{n_det} detected channels) -> queue for Pass E '
              f'manual re-extraction at night_median_acquisition + AD',
              flush=True)
    return med, outliers


def _do_finalize(work_subdir: Path, force: bool=False,
                 coadd_mode: str = 'both') -> int:
    """Core entry point that the CLI and the auto-hook both call."""
    if not work_subdir.exists():
        print(f'No such work subdir: {work_subdir}', file=sys.stderr)
        return 1

    out_per = work_subdir / 'merged_per_channel'
    out_merged = work_subdir / 'merged'
    log_dir = work_subdir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_to = log_dir / 'ngps_finalize.log'

    # Per-(target, channel) trace-detection records accumulated through
    # this run.  Written to ``<work_subdir>/trace_history.jsonl`` at the
    # end so cross-night statistics can be built by concatenating files.
    night_trace_records: list[dict] = []

    by_target = collate_per_channel(work_subdir)
    if not by_target:
        print(f'No spec1d files found under {work_subdir}/setup_*',
              file=sys.stderr)
        return 1

    std_target = find_std_target(by_target)
    if std_target is None:
        print(f'No standard star found in {work_subdir}', file=sys.stderr)
        return 1
    print(f'std={std_target}  '
          f'(CALSPEC truth read from each channel\'s sens_*.fits)')

    # 1) Per-channel coadd of std (parallel across channels; each
    # channel runs its own pypeit_coadd_1dspec subprocess and these
    # are trivially independent).  The std defines the per-channel
    # central SLIT id and SPAT reference -- ALL science picks downstream
    # anchor on these values, never re-derive "central slit" from a
    # science file's own slit list.
    std_per_chan: dict[str, Path] = {}
    std_airmass: dict[str, float] = {}
    std_spat_per_chan: dict[str, int] = {}
    std_slit_per_chan: dict[str, int] = {}

    def _coadd_std_one(chan: str, s1ds: list[Path]) -> tuple[str, dict | None]:
        info = identify_std_slit_and_spat(s1ds[0])
        if info is None:
            return chan, None
        slit_id, spat = info
        path = coadd_std_per_channel(std_target, chan, s1ds, out_per,
                                     log_to, slit_id=slit_id, force=force)
        if path is None:
            return chan, None
        am = airmass_from_spec1d(s1ds[0])
        geom = obs_geometry_from_spec1d(s1ds[0])
        rec = {
            'night': work_subdir.name,
            'target': std_target,
            'channel': chan,
            'frames': [_frame_from_spec1d(fp) for fp in s1ds],
            'is_std': True,
            'std_target': std_target,
            'std_spat': spat,
            'std_slit': slit_id,
            'detected_spat': spat,
            'offset_pix': 0.0,
            'detection_pass': 'A',
            'target_spat': spat,
            'acquisition_pix': 0.0,
            'ad_pix': 0.0,
            'ra_deg':  geom['ra_deg'],  'dec_deg': geom['dec_deg'],
            'mjd':     geom['mjd'],     'pa_deg':  geom['pa_deg'],
            'airmass': geom['airmass'],
        }
        return chan, {'path': path, 'am': am, 'spat': spat,
                      'slit': slit_id, 'rec': rec}

    std_items = list(by_target[std_target].items())
    with ThreadPoolExecutor(max_workers=_max_workers()) as pool:
        futs = [pool.submit(_coadd_std_one, chan, s1ds)
                for chan, s1ds in std_items]
        for fut in as_completed(futs):
            chan, result = fut.result()
            if result is None:
                continue
            std_per_chan[chan] = result['path']
            if result['am'] is not None:
                std_airmass[chan] = result['am']
            if result['spat'] is not None:
                std_spat_per_chan[chan] = result['spat']
            if result['slit'] is not None:
                std_slit_per_chan[chan] = result['slit']
            night_trace_records.append(result['rec'])
    print(f'  std central slit per channel: {std_slit_per_chan}')
    print(f'  std central-slit SPAT per channel: {std_spat_per_chan}')

    if not std_per_chan:
        print('failed to coadd standard for any channel', file=sys.stderr)
        return 1
    # Use the median airmass across channels (they're observed
    # simultaneously so should agree; this just guards against any
    # missing-header oddity).
    am_std = float(np.nanmedian(list(std_airmass.values())))
    print(f'  std per-channel coadds: {sorted(std_per_chan)}  '
          f'airmass_std={am_std:.3f}')

    # 2) Per-channel empirical T (cached only conceptually -- cheap).
    # CALSPEC truth flux is read from each channel's sens_*.fits
    # (column SENS_STD_MODEL_FLAM), produced by pypeit_sensfunc.  No
    # external CALSPEC directory is required.
    T_per_chan: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chan, p in std_per_chan.items():
        # Find this channel's per-frame std spec1d (the one
        # pypeit_sensfunc was run on); the sens_*.fits sits next to it.
        per_frame_std = by_target[std_target].get(chan, [None])[0]
        sens_path = (find_sens_for_std_spec1d(per_frame_std)
                     if per_frame_std else None)
        if sens_path is None:
            print(f'  [warn] T_{chan}: no sens_*.fits found for std',
                  file=sys.stderr)
            T_per_chan[chan] = (np.array([]), np.array([]))
            continue
        try:
            w, T = empirical_T_per_channel(p, sens_path, chan)
            T_per_chan[chan] = (w, T)
            depth = 1.0 - np.nanmin(T) if np.isfinite(np.nanmin(T)) else 0.0
            print(f'  T_{chan}: deepest absorption = {depth:.2f} '
                  f'(min T = {np.nanmin(T):.3f})')
        except Exception as e:
            print(f'  [warn] T_{chan} failed: {e}', file=sys.stderr)
            T_per_chan[chan] = (np.array([]), np.array([]))

    # 3) For each science target: joint cross-channel pick + coadd
    #    + correct + merge.  Targets are processed IN PARALLEL (each
    #    is fully independent given the std results); within a single
    #    target, the per-channel coadds remain sequential because they
    #    are short and parallelizing them would multiply the subprocess
    #    count without much gain.
    #
    # Trace selection enforces the NGPS hard constraint that all four
    # channels share a single per-target acquisition offset modulo AD
    # (see ``ngps_channels_share_acquisition.md``).  See
    # ``constrained_pick_per_target`` for the two-pass joint-pick
    # algorithm; the per-channel pick is NEVER independent because the
    # channels view the same slicer light and a per-channel deviation
    # beyond AD is, by construction, impossible.
    sci_targets = [(t, cm) for t, cm in sorted(by_target.items())
                   if t != std_target]

    def _process_one_science(target: str,
                             chan_map: dict[str, list[Path]]
                             ) -> dict:
        # Geometry for this target's exposure (used by the AD model in
        # the joint pick).  Picked from the first available spec1d
        # since geometry is constant across the four simultaneously
        # exposed channels.
        first_s1d = None
        for chan, s1ds in chan_map.items():
            if s1ds:
                first_s1d = s1ds[0]
                break
        geom = (obs_geometry_from_spec1d(first_s1d)
                if first_s1d is not None
                else {'ra_deg': None, 'dec_deg': None, 'mjd': None,
                      'pa_deg': None, 'airmass': None})

        chan_state, acquisition, ad_pix = constrained_pick_per_target(
            target, chan_map, std_spat_per_chan, std_slit_per_chan, geom)

        sci_per_chan: dict[str, Path] = {}
        sci_airmass: dict[str, float] = {}
        for chan, st in chan_state.items():
            if not st['rows']:
                if st['target_spat'] is not None:
                    print(f'[{target} {chan}] no SpecObj within constrained '
                          f'tolerance of predicted SPAT {st["target_spat"]} '
                          f'(acq={acquisition}, AD={st["ad_pix"]:+.1f}); '
                          f'channel needs manual extraction at the std '
                          f'trace shape (TODO)', file=sys.stderr)
                continue
            path = coadd_from_rows(target, chan, st['rows'], out_per,
                                   log_to, force=force)
            if path is None:
                continue
            sci_per_chan[chan] = path
            am = airmass_from_spec1d(chan_map[chan][0])
            if am is not None:
                sci_airmass[chan] = am

        if acquisition is not None:
            offsets_repr = ' '.join(
                f'{ch}:{(st["picked_spat"] - std_spat_per_chan.get(ch, 0)):+.1f}'
                for ch, st in chan_state.items()
                if st['picked_spat'] is not None
                and std_spat_per_chan.get(ch) is not None)
            print(f'[{target}] acquisition={acquisition:+.2f} pix  '
                  f'AD=' + ' '.join(f'{ch}:{ad_pix.get(ch, 0):+.1f}'
                                     for ch in sorted(ad_pix))
                  + f'  offsets=({offsets_repr})', flush=True)

        # Trace records for this target's channels (one per channel)
        records: list[dict] = []
        for chan, s1ds in chan_map.items():
            if not s1ds:
                continue
            sspat = std_spat_per_chan.get(chan)
            geom_ch = obs_geometry_from_spec1d(s1ds[0])
            st = chan_state[chan]
            picked_spat = st['picked_spat']
            offset_pix = (float(picked_spat - sspat)
                          if (picked_spat is not None and sspat is not None)
                          else None)
            records.append({
                'night': work_subdir.name,
                'target': target,
                'channel': chan,
                'frames': [_frame_from_spec1d(fp) for fp in s1ds],
                'is_std': False,
                'std_target': std_target,
                'std_spat': sspat,
                'detected_spat': picked_spat,
                'offset_pix': offset_pix,
                'detection_pass': st['detection_pass'],
                'target_spat': st['target_spat'],
                'acquisition_pix': st['acquisition'],
                'ad_pix': st['ad_pix'],
                'ra_deg':  geom_ch['ra_deg'],  'dec_deg': geom_ch['dec_deg'],
                'mjd':     geom_ch['mjd'],     'pa_deg':  geom_ch['pa_deg'],
                'airmass': geom_ch['airmass'],
            })

        if not sci_per_chan:
            print(f'[{target}] no central-slit detection within '
                  f'{SCIENCE_TRACE_TOL_PIX} pix of the std SPAT in ANY '
                  f'channel.  All channels need manual extraction at '
                  f'the std trace shape (TODO).', file=sys.stderr)
            return {'target': target, 'records': records,
                    'acquisition': acquisition,
                    'sci_per_chan': sci_per_chan, 'sci_airmass': sci_airmass,
                    'merged': False}

        am_sci = (float(np.nanmedian(list(sci_airmass.values())))
                  if sci_airmass else am_std)
        ratio = am_sci / am_std

        corrected: dict[str, Path] = {}
        for chan, p in sci_per_chan.items():
            w_T, T = T_per_chan.get(chan, (np.array([]), np.array([])))
            if T.size == 0:
                corrected[chan] = p
                continue
            out = p.with_name(p.stem + '_tellcorr.fits')
            apply_correction(p, w_T, T, ratio, out)
            corrected[chan] = out

        out_merged.mkdir(parents=True, exist_ok=True)
        merged_out = out_merged / f'{target}.fits'
        merge_corrected(corrected, merged_out)
        print(f'[{target}] airmass_sci={am_sci:.3f} ratio={ratio:.3f}  '
              f'channels={sorted(corrected)}  -> {merged_out.name}',
              flush=True)
        return {'target': target, 'records': records,
                'acquisition': acquisition,
                'sci_per_chan': sci_per_chan, 'sci_airmass': sci_airmass,
                'merged': True}

    # Parallel per-target processing
    target_results: dict[str, dict] = {}
    n_done = 0
    with ThreadPoolExecutor(max_workers=_max_workers()) as pool:
        futs = {pool.submit(_process_one_science, t, cm): t
                for t, cm in sci_targets}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                print(f'[{t}] _process_one_science failed: '
                      f'{type(exc).__name__}: {exc}', file=sys.stderr)
                continue
            target_results[t] = res
            night_trace_records.extend(res['records'])
            if res['merged']:
                n_done += 1

    # 4) SEQUENTIAL Pass D: cross-target acquisition-stats consistency
    # check.  Must run after all per-target work because it requires
    # the night's full acquisition-offset distribution.  Returns the
    # night-median acquisition and the list of outlier targets to be
    # re-extracted in Pass E.
    night_median_acq, outliers = _pass_d_review(
        target_results, night_trace_records, work_subdir)

    # 5) Pass E: manual OPT re-extraction for outliers, via direct
    # ``pypeit.core.extract.extract_optimal`` calls on each spec2d.
    # No run_pypeit re-run.  The std's slit_id + the night-median
    # acquisition + the per-channel AD model give the target SPAT;
    # extract_optimal with the night-averaged spatial profile at that
    # SPAT plus Nlam_to_Flam for the sensfunc conversion produces a
    # flux-cal'd 1D that drops in as a per-channel coadd file
    # replacement.
    if outliers and np.isfinite(night_median_acq):
        # Build the per-channel night-averaged 1D spatial profile
        # from the std + every Pass A science detection.  This
        # captures the slicer's actual non-Gaussian central-slice
        # profile, much more faithful than a Gaussian.
        std_per_chan_s1ds = by_target.get(std_target, {})
        night_profile_per_chan = _build_night_profile_per_chan(
            target_results, std_target, std_per_chan_s1ds,
            std_spat_per_chan, std_slit_per_chan, by_target)
        _pass_e_extract_via_api(outliers, night_median_acq, target_results,
                                std_spat_per_chan, std_slit_per_chan,
                                by_target, T_per_chan, am_std,
                                out_per, out_merged, log_dir, work_subdir,
                                night_trace_records, std_target,
                                night_profile_per_chan=night_profile_per_chan)

    # Also produce a merged std output (no correction; just the merge
    # of per-channel std files, useful for diagnostics).
    if std_per_chan:
        merged_std = out_merged / f'{std_target}.fits'
        merge_corrected(std_per_chan, merged_std)
        print(f'[{std_target}] (std merge) -> {merged_std.name}')

    print(f'wrote {n_done} per-channel-corrected merged spectra to '
          f'{out_merged}', flush=True)

    # Persist per-(target, channel) trace-detection records for this
    # night.  Cross-night aggregation can `cat work/*/trace_history.jsonl`
    # to study per-channel std-relative offsets, their airmass / PA
    # behavior, and refine the prediction model over time.
    if night_trace_records:
        hist_path = write_trace_history(work_subdir, night_trace_records)
        n_detected = sum(1 for r in night_trace_records
                         if r['detection_pass'] is not None
                         and not r.get('is_std'))
        n_total = sum(1 for r in night_trace_records if not r.get('is_std'))
        print(f'wrote {len(night_trace_records)} trace records '
              f'({n_detected}/{n_total} science detections) to '
              f'{hist_path}', flush=True)

    # ----- 2D-coadd parallel branch -----
    # Always runs the existing 1D path above (trace history, Pass D/E,
    # telluric, merge into ``merged/`` + ``merged_per_channel/``).  When
    # coadd_mode == 'both' we ALSO run pypeit_coadd_2dspec on the
    # spec2d files for every (target, channel), then convert the
    # extracted SpecObj to OneSpec format and re-do the telluric +
    # multi-channel merge -- producing parallel ``merged_2d/`` +
    # ``merged_per_channel_2d/`` outputs that downstream consumers
    # (Fritz upload, paper figures) prefer when present.  No effect
    # on the 1D outputs.
    if coadd_mode == 'both':
        _do_finalize_2d_branch(work_subdir, by_target, std_target,
                               std_per_chan, std_spat_per_chan,
                               std_slit_per_chan, T_per_chan, am_std,
                               log_dir, force)

    return 0


def _do_finalize_2d_branch(work_subdir: Path, by_target: dict,
                           std_target: str,
                           std_per_chan: dict[str, Path],
                           std_spat_per_chan: dict[str, int],
                           std_slit_per_chan: dict[str, int],
                           T_per_chan: dict, am_std: float,
                           log_dir: Path, force: bool) -> None:
    """Run pypeit_coadd_2dspec on every (target, channel)'s spec2d
    files, convert results to OneSpec, and produce a parallel set of
    telluric-corrected merged outputs at ``merged_2d/`` +
    ``merged_per_channel_2d/``.  Independent of the 1D pipeline; both
    products coexist and downstream consumers can pick which to use."""
    out_per_2d = work_subdir / 'merged_per_channel_2d'
    out_merged_2d = work_subdir / 'merged_2d'
    out_per_2d.mkdir(parents=True, exist_ok=True)
    log_to = log_dir / 'ngps_finalize_2d.log'

    # Per-channel sensfunc paths (from the 1D pipeline's flux-cal stage)
    sens_per_chan: dict[str, Path] = {}
    for ch in CHANNELS:
        chan_dir = work_subdir / f'setup_{ch}'
        cfg_dirs = sorted(chan_dir.glob(f'p200_ngps_{ch}_*'))
        if not cfg_dirs:
            continue
        sens_files = sorted((cfg_dirs[0] / 'Science').glob('sens_*.fits'))
        if sens_files:
            sens_per_chan[ch] = sens_files[0]
    if not sens_per_chan:
        print('[2d] no sensfuncs found; skipping 2d-coadd branch',
              file=sys.stderr)
        return

    print(f'\n[2d] running pypeit_coadd_2dspec for std + '
          f'{len(by_target)-1} science targets...', flush=True)

    # ---- std first to fix the per-channel central slit + SPAT in the
    # COADDED frame (slit IDs differ from the per-frame frame).
    std_2d_per_chan: dict[str, Path] = {}
    std_2d_slit_per_chan: dict[str, int] = {}
    std_2d_spat_per_chan: dict[str, int] = {}

    def _do_std_one(chan: str, s1ds: list[Path]) -> tuple[str, dict | None]:
        sens = sens_per_chan.get(chan)
        if sens is None:
            return chan, None
        coadd_spec1d = coadd2d_per_target_channel(
            std_target, chan, s1ds, sens, out_per_2d, log_to, force=force)
        if coadd_spec1d is None:
            return chan, None
        info = identify_std_slit_and_spat(coadd_spec1d)
        if info is None:
            return chan, None
        slit_id, spat = info
        return chan, {'spec1d': coadd_spec1d, 'slit': slit_id, 'spat': spat}

    with ThreadPoolExecutor(max_workers=_max_workers()) as pool:
        futs = [pool.submit(_do_std_one, ch, s1ds)
                for ch, s1ds in by_target[std_target].items()]
        for fut in as_completed(futs):
            chan, res = fut.result()
            if res is None:
                continue
            std_2d_per_chan[chan] = res['spec1d']
            std_2d_slit_per_chan[chan] = res['slit']
            std_2d_spat_per_chan[chan] = res['spat']
    print(f'  [2d] std central slit/SPAT (coadd2d frame): '
          f'slits={std_2d_slit_per_chan}, spats={std_2d_spat_per_chan}',
          flush=True)

    if not std_2d_per_chan:
        print('[2d] std coadd2d produced nothing; aborting 2d branch',
              file=sys.stderr)
        return

    # ---- Build per-channel std OneSpec for the std merge later
    for ch, sd_spec1d in std_2d_per_chan.items():
        slit_id = std_2d_slit_per_chan.get(ch)
        spat = std_2d_spat_per_chan.get(ch)
        if slit_id is None or spat is None:
            continue
        out = out_per_2d / f'{std_target}_{ch.upper()}.fits'
        _coadd2d_to_onespec(sd_spec1d, slit_id, int(spat), out,
                            max_distance=5)

    # ---- Per-target science 2d-coadd
    sci_targets = [(t, cm) for t, cm in sorted(by_target.items())
                   if t != std_target]
    n_done = 0

    def _do_sci_one(target: str, chan_map: dict[str, list[Path]]) -> str | None:
        new_per_chan: dict[str, Path] = {}
        new_airmass: dict[str, float] = {}
        for ch, s1ds in chan_map.items():
            sens = sens_per_chan.get(ch)
            slit_id = std_2d_slit_per_chan.get(ch)
            spat = std_2d_spat_per_chan.get(ch)
            if sens is None or slit_id is None or spat is None:
                continue
            coadd_spec1d = coadd2d_per_target_channel(
                target, ch, s1ds, sens, out_per_2d, log_to, force=force)
            if coadd_spec1d is None:
                continue
            out = out_per_2d / f'{target}_{ch.upper()}.fits'
            picked = _coadd2d_to_onespec(coadd_spec1d, slit_id, int(spat),
                                         out, max_distance=SCIENCE_TRACE_TOL_PIX)
            if picked is None:
                print(f'  [2d {target} {ch}] no SpecObj on slit {slit_id} '
                      f'within {SCIENCE_TRACE_TOL_PIX} pix of std spat '
                      f'{spat}', file=sys.stderr)
                continue
            new_per_chan[ch] = out
            am = airmass_from_spec1d(s1ds[0])
            if am is not None:
                new_airmass[ch] = am

        if not new_per_chan:
            print(f'  [2d {target}] no channels recovered', file=sys.stderr)
            return None

        # Telluric correction + 4-channel merge -- mirrors the 1D path
        am_sci = (float(np.nanmedian(list(new_airmass.values())))
                  if new_airmass else am_std)
        ratio = am_sci / am_std
        corrected: dict[str, Path] = {}
        for ch, p in new_per_chan.items():
            w_T, T = T_per_chan.get(ch, (np.array([]), np.array([])))
            if T.size == 0:
                corrected[ch] = p
                continue
            tc = p.with_name(p.stem + '_tellcorr.fits')
            apply_correction(p, w_T, T, ratio, tc)
            corrected[ch] = tc
        out_merged_2d.mkdir(parents=True, exist_ok=True)
        merged_out = out_merged_2d / f'{target}.fits'
        merge_corrected(corrected, merged_out)
        print(f'  [2d {target}] airmass_sci={am_sci:.3f} '
              f'ratio={ratio:.3f}  channels={sorted(corrected)} -> '
              f'{merged_out.name}', flush=True)
        return target

    with ThreadPoolExecutor(max_workers=_max_workers()) as pool:
        futs = {pool.submit(_do_sci_one, t, cm): t
                for t, cm in sci_targets}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                if fut.result() is not None:
                    n_done += 1
            except Exception as exc:
                print(f'  [2d {t}] failed: {type(exc).__name__}: {exc}',
                      file=sys.stderr)

    # Std merge (no tellcor)
    if std_2d_per_chan:
        std_per_chan_onespec: dict[str, Path] = {}
        for ch in std_2d_per_chan:
            p = out_per_2d / f'{std_target}_{ch.upper()}.fits'
            if p.exists():
                std_per_chan_onespec[ch] = p
        if std_per_chan_onespec:
            merged_std = out_merged_2d / f'{std_target}.fits'
            merge_corrected(std_per_chan_onespec, merged_std)
            print(f'  [2d {std_target}] (std merge) -> {merged_std.name}')

    print(f'[2d] wrote {n_done} 2d-coadded merged spectra to '
          f'{out_merged_2d}', flush=True)


from pypeit.scripts import scriptbase


class NGPSFinalize(scriptbase.ScriptBase):
    """CLI wrapper around ``_do_finalize`` so this module can be invoked
    as ``python -m ngps_pipeline.finalize 20260501``.  PypeIt's
    ``ScriptBase`` is reused only for argparse + entry-point ergonomics;
    this class is NOT registered as a pypeit console_script (the
    module deliberately lives OUTSIDE the pypeit/ tree -- see the
    module docstring).  Runs the post-``run_pypeit`` finalize stage
    for an NGPS night: central-slit trace selection (closest to the
    std star's central-slit SPAT, with atmospheric-dispersion fallback
    prediction for missing channels), per-channel coadd, empirical
    airmass-scaled telluric correction, and the inverse-variance-
    weighted multi-channel merge into one science-ready 1D spectrum
    per target."""

    @classmethod
    def name(cls):
        return 'ngps_finalize'

    @classmethod
    def get_parser(cls, width=None):
        parser = super().get_parser(
            description='NGPS finalize: trace selection + per-channel '
                        'coadd + telluric correction + 4-channel merge',
            width=width)
        parser.add_argument('subdir',
                            help='Date subdir under work/ (e.g. 20260501)')
        parser.add_argument('--force', action='store_true',
                            help='Re-run all steps; ignore caches.')
        parser.add_argument('--coadd-mode', default='both',
                            choices=['1d', 'both'],
                            help='Coadd path(s) to run.  "1d" = '
                                 'inverse-variance per-frame-OPT-then-1d-'
                                 'coadd only.  "both" = also run '
                                 '``pypeit_coadd_2dspec`` and produce '
                                 '``merged_2d/`` + ``merged_per_channel_2d/`` '
                                 '(robust at low per-frame SNR).  Default '
                                 'both.')
        return parser

    @classmethod
    def main(cls, args):
        return _do_finalize(WORK_ROOT/args.subdir, force=args.force,
                            coadd_mode=args.coadd_mode)


def auto_run_for_pypeit_file(pypeit_file: Path) -> int:
    """Best-effort discovery of the night subdir from a .pypeit file
    path, then call ``_do_finalize``.  Used by the auto-hook in
    ``p200_ngps.py``: after ``run_pypeit`` finishes, walk the
    ``setup_<chan>`` parent up to ``work/<night>`` and run finalize
    once per night.  No-ops if ``work/<night>`` cannot be located.
    """
    try:
        pf = Path(pypeit_file).resolve()
        # ../setup_<ch>/p200_ngps_<ch>_<setup>/<file>.pypeit
        # so night = parents[2].name
        night_dir = pf.parents[2]
        if night_dir.parent.name != 'work':
            return 0
        return _do_finalize(night_dir, force=False)
    except Exception as exc:
        print(f'[auto-finalize] skipped: {type(exc).__name__}: {exc}',
              file=sys.stderr)
        return 0


if __name__ == '__main__':
    NGPSFinalize.entry_point()
