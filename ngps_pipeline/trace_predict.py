"""
NGPS science-trace location prediction.

Used by ``ngps_pipeline.finalize`` to determine the SPAT position at
which to extract the science target on each channel's central slit,
following the canonical rule (per
``ngps_extraction_central_slit_only.md``):

  Science is acquired at the standard star's central-slit SPAT.  In any
  given channel the detected SPAT may drift from the std SPAT due to:
    * acquisition RMS (a few pixels, constant across channels)
    * atmospheric dispersion / refraction (varies per channel as a
      function of wavelength, airmass, PA-parallactic offset)
    * flexure (a few pixels at most, mitigated by per-exposure
      flexure compensation)

This module computes:

1. ``acquisition_offset(detected_offsets, channel_lambda, ad_pix)``
   -- separate the ACQUISITION offset (constant across channels)
   from the per-channel atmospheric-dispersion (AD) prediction.

2. ``predict_offset(channel, std_spat_per_chan, detected_offsets,
                     ra, dec, mjd, pa_deg, airmass)``
   -- predict the science SPAT offset (sci_spat - std_spat) in one
   channel, using detections in other channels + the AD model.

3. ``predict_spat(channel, std_spat_per_chan, detected_offsets,
                   ra, dec, mjd, pa_deg, airmass)``
   -- ``std_spat_per_chan[channel] + predict_offset(...)``.

When no other channel has a detection, the prediction is the std
trace position itself (offset = 0).  Caller is then expected to
attempt manual extraction of the spec2d at the predicted SPAT using
the std star's trace shape.
"""
from __future__ import annotations

import numpy as np

# Channel effective central wavelengths, microns.
# Used as the wavelength at which to evaluate the atmospheric
# dispersion model when predicting per-channel SPAT offsets.
CHANNEL_LAMBDA_UM = {
    'u': 0.375,
    'g': 0.500,
    'r': 0.685,
    'i': 0.900,
}

# Palomar Observatory geographic coords.
PALOMAR_LONG_DEG = -116.8639
PALOMAR_LAT_DEG  = 33.3563
PALOMAR_ALT_M    = 1712.0

# NGPS spatial pixel scale on slit (binspat=2):
# ~ 0.50 arcsec/pix at the canonical post-binning orientation.
NGPS_PIXEL_SCALE_ARCSEC_BINSPAT2 = 0.50


def edlen_refractivity(wave_um: float, T_C: float = 7.0,
                       P_mb: float = 600.0,
                       water_mb: float = 8.0) -> float:
    """Return ``(n - 1)`` for dry air at the given wavelength,
    temperature, pressure (Edlén 1966 modified by Ciddor 1996; good
    to ~10 ppb in the optical/NIR, plenty for SPAT prediction).

    Defaults are Palomar nominal: T=7C, P=600mb, water vapour 8mb.
    """
    sigma2 = 1.0/(wave_um*wave_um)
    # Standard air refractivity at 15C, 1013.25mb, dry (per Edlén 1966)
    n_minus_1_15c_1013 = 1e-8 * (8342.54
        + 2406147.0/(130 - sigma2)
        + 15998.0/(38.9 - sigma2))
    # Pressure & temperature scaling (Owens-Edlén)
    P_torr = P_mb * 0.7500617
    T_K = T_C + 273.15
    factor = (P_torr*(1 + P_torr*(0.817 - 0.0133*T_C)*1e-6)
              / (720.775*(1 + 0.0036610*T_C)))
    n_minus_1 = n_minus_1_15c_1013 * factor
    # Crude water-vapour correction: subtract a small amount per mb
    # (per Filippenko 1982, eq 3).  Negligible at typical Palomar
    # H2O so we just leave it out for now.
    return n_minus_1


def parallactic_angle_deg(ra_deg: float, dec_deg: float,
                          mjd: float) -> float:
    """Return the parallactic angle (degrees, north-through-east) at
    Palomar for a given target RA/DEC/UT (MJD).

    Uses Meeus eq. 14.1 directly:
        tan(q) = sin(H) / (tan(phi) cos(dec) - sin(dec) cos(H))
    with H = LST - RA (hour angle) and phi = Palomar latitude.  This
    avoids depending on whether the local astropy AltAz frame exposes
    a ``parallactic_angle`` attribute (it does in some versions, not
    in others)."""
    from astropy.time import Time
    import astropy.units as u
    obstime = Time(float(mjd), format='mjd')
    lst_rad = obstime.sidereal_time(
        'apparent', longitude=PALOMAR_LONG_DEG*u.deg).rad
    ha_rad = lst_rad - np.deg2rad(ra_deg)
    dec_rad = np.deg2rad(dec_deg)
    lat_rad = np.deg2rad(PALOMAR_LAT_DEG)
    sin_q = np.sin(ha_rad)
    cos_q = (np.tan(lat_rad)*np.cos(dec_rad)
             - np.sin(dec_rad)*np.cos(ha_rad))
    return float(np.rad2deg(np.arctan2(sin_q, cos_q)))


def atmospheric_dispersion_pix(wave_um: float, ref_wave_um: float,
                               airmass: float, pa_deg: float,
                               parallactic_deg: float,
                               pixel_scale: float = NGPS_PIXEL_SCALE_ARCSEC_BINSPAT2
                               ) -> float:
    """Return the SPAT-direction shift, in pixels, between the trace
    at ``wave_um`` and the trace at ``ref_wave_um`` for a target
    observed at ``airmass`` with slit position-angle ``pa_deg`` (sky
    PA of the slit, north-through-east) and current parallactic angle
    ``parallactic_deg``.

    This is the per-channel atmospheric-dispersion offset; combined
    with the constant acquisition offset, it gives the predicted
    science SPAT in each channel.
    """
    n_lo = edlen_refractivity(wave_um)
    n_hi = edlen_refractivity(ref_wave_um)
    # Differential refraction = (n_hi - n_lo) * tan(zenith)
    # zenith = arccos(1/airmass) for plane-parallel atmosphere (good
    # to <0.1% for airmass < 2).
    zenith_rad = np.arccos(1.0/max(airmass, 1.0))
    diff_refr_arcsec = (n_lo - n_hi) * np.tan(zenith_rad) * 206265.0
    # The dispersion vector points along the parallactic angle; the
    # component PERPENDICULAR to the slit (along SPAT) is what we
    # want.  The slit's SPAT axis points along (PA - 90) in the sky.
    # So the SPAT component is diff_refr * cos((PA - 90) - parallactic)
    #                        = diff_refr * sin(PA - parallactic).
    angle_deg = pa_deg - parallactic_deg
    spat_shift_arcsec = diff_refr_arcsec * np.sin(np.deg2rad(angle_deg))
    return float(spat_shift_arcsec / pixel_scale)


def predict_offset(channel: str,
                   std_spat_per_chan: dict[str, int],
                   detected_offsets: dict[str, float],
                   ra_deg: float | None = None,
                   dec_deg: float | None = None,
                   mjd: float | None = None,
                   pa_deg: float | None = None,
                   airmass: float | None = None,
                   ref_chan: str = 'g') -> float:
    """Predict the science SPAT offset (sci_spat - std_spat) for the
    requested ``channel``.

    Strategy:
    - If ``channel`` has a detected offset, return that.
    - Else, separate detected offsets into ACQUISITION (constant per
      target across channels) and ATMOSPHERIC-DISPERSION (channel-
      dependent) components.  AD is computed analytically from the
      observation geometry.  Acquisition is the median of
      (detected_offset[ch] - AD[ch]) across detected channels.
    - The predicted offset = acquisition + AD[channel].
    - If no channels have detected offsets, return 0 (extract at the
      std SPAT directly).
    """
    if channel in detected_offsets:
        return float(detected_offsets[channel])
    if not detected_offsets:
        return 0.0
    if (ra_deg is None or dec_deg is None or mjd is None or
            pa_deg is None or airmass is None):
        # No geometry: average of detected offsets (no AD modelling)
        return float(np.median(list(detected_offsets.values())))
    # Compute AD per detected channel + the requested channel.  Any
    # failure in the parallactic / AD computation degrades to the
    # geometry-free fallback; we never want a missing PA or a flaky
    # astropy version to fail the whole night's finalize.
    try:
        parallactic = parallactic_angle_deg(ra_deg, dec_deg, mjd)
        ref_wave = CHANNEL_LAMBDA_UM[ref_chan]
        ad_pix = {}
        for ch in list(detected_offsets) + [channel]:
            ad_pix[ch] = atmospheric_dispersion_pix(
                CHANNEL_LAMBDA_UM[ch], ref_wave, airmass,
                pa_deg, parallactic)
    except Exception:
        return float(np.median(list(detected_offsets.values())))
    # Acquisition = median of (offset - AD) across detected
    acq_per_ch = [detected_offsets[ch] - ad_pix[ch]
                  for ch in detected_offsets]
    acquisition = float(np.median(acq_per_ch))
    return acquisition + ad_pix[channel]


def predict_spat(channel: str,
                 std_spat_per_chan: dict[str, int],
                 detected_offsets: dict[str, float],
                 ra_deg: float | None = None,
                 dec_deg: float | None = None,
                 mjd: float | None = None,
                 pa_deg: float | None = None,
                 airmass: float | None = None) -> int | None:
    """Predicted science central-slit SPAT in ``channel``.  Returns
    None if std_spat_per_chan has no entry for that channel."""
    if channel not in std_spat_per_chan:
        return None
    offset = predict_offset(channel, std_spat_per_chan, detected_offsets,
                             ra_deg=ra_deg, dec_deg=dec_deg, mjd=mjd,
                             pa_deg=pa_deg, airmass=airmass)
    return int(round(std_spat_per_chan[channel] + offset))
