# ngps_pipeline

Operational wrapper that drives [PypeIt](https://github.com/pypeit/PypeIt)
through a full night of [NGPS](https://sites.astro.caltech.edu/~cfremling/)
(Palomar Next Generation Spectrograph) commissioning / science data:
per-channel `pypeit_setup` → `run_pypeit` → finalization (object trace
prediction, cross-channel merging, coadding).

This repository is the lean, public companion to the internal NGPS quicklook
system at Palomar — analogous to LPipe (Perley 2019) sitting beside the LRIS
PypeIt support. The GUI and quicklook-database components are deliberately
not included here.

## Layout

```
ngps_pipeline/
├── config.py         # TOML/env-based configuration loader.
├── reduce.py         # End-to-end "reduce a night" entry point.
├── finalize.py       # Post-reduction trace prediction, channel merging, coadds.
├── trace_predict.py  # Object trace prediction across channels.
└── __init__.py
CAPABILITIES.md       # Detailed description of what the wrapper does.
```

## Requirements

- Python 3.11+ (uses `tomllib`).
- PypeIt with NGPS support: the `ngps_ugri` branch on
  [cfremling/PypeIt](https://github.com/cfremling/PypeIt/tree/ngps_ugri),
  or upstream PypeIt once the NGPS u/g rewrite lands.
- `numpy`, `astropy` (pulled in by PypeIt).

## Quick start

```bash
# 1. Install PypeIt with NGPS u/g/r/i support
pip install git+https://github.com/cfremling/PypeIt.git@ngps_ugri

# 2. Install this package
pip install -e .

# 3. Configure paths (see config.py for the keys)
export NGPS_PIPELINE_TOML=/path/to/ngps_pipeline.toml

# 4. Run a night
python -m ngps_pipeline.reduce --date 20260501 --reduction-name nightly
```

## Notes

- The `--skip-db-import` flag and the trailing `from ngps_pipeline import
  db` block in `reduce.py` are no-ops in this public build (the `db`
  module is part of the internal quicklook stack and is not shipped here).
  The block is wrapped in `try/except` and will print a single
  `[db] import failed: ...` line on completion, which is harmless.

## Status

Pre-1.0, expect breaking changes. Targets the NGPS commissioning data taken
during the 2024–2026 commissioning campaign.

## License

BSD-3-Clause, matching PypeIt.
