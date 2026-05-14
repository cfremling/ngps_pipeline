"""
ngps_pipeline configuration loader.

All paths the pipeline writes to are configured via a TOML file with
**absolute paths** so the package isn't tied to where it's checked
out.  The PypeIt CLI tools (``pypeit_setup``, ``run_pypeit``,
``pypeit_sensfunc``, ``pypeit_flux_calib``, ``pypeit_coadd_1dspec``,
``pypeit_coadd_2dspec``) are looked up via the running Python's
sibling ``bin/`` directory (so a normal ``pip install pypeit`` puts
them on the same path as ``sys.executable``); no path configuration
is required for pypeit itself.

Config file resolution order (first match wins):

  1. ``$NGPS_PIPELINE_CONFIG`` env var (full path)
  2. ``~/.config/ngps_pipeline.toml``
  3. Repo root: ``<dir-of-ngps_pipeline-package>/../ngps_pipeline.toml``
     (development convenience)
  4. Built-in defaults (sensible for a single-user laptop)

Example ``ngps_pipeline.toml``::

    work_dir = "/Users/me/Projects/NGPS/NGPS_Pypeit/work"
    db_path  = "/Users/me/Projects/NGPS/NGPS_Pypeit/work/ngps_db.sqlite"

    [palomar]
    longitude_deg = -116.8639
    latitude_deg  = 33.3563
    altitude_m    = 1712.0
"""
from __future__ import annotations

import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------- defaults
DEFAULT_CONFIG: dict[str, Any] = {
    'work_dir': '~/ngps_data/work',
    'db_path':  '~/ngps_data/ngps_db.sqlite',
    'palomar': {
        'longitude_deg': -116.8639,
        'latitude_deg':   33.3563,
        'altitude_m':     1712.0,
    },
}


# --------------------------------------------------------------------- load
def _expand(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _config_search_paths() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get('NGPS_PIPELINE_CONFIG')
    if env:
        out.append(Path(env).expanduser())
    out.append(Path.home() / '.config' / 'ngps_pipeline.toml')
    # Repo root development fallback: NGPS_Pypeit/ngps_pipeline.toml
    out.append(Path(__file__).resolve().parent.parent / 'ngps_pipeline.toml')
    return out


def load_config() -> dict[str, Any]:
    """Load the configuration as a dict.  Paths are absolute Path objects.
    The dict has a ``_source`` key naming where the values came from
    (a path or ``'(defaults)'``)."""
    cfg: dict[str, Any] = {**DEFAULT_CONFIG}
    cfg['_source'] = '(defaults)'
    for p in _config_search_paths():
        if p.exists():
            with p.open('rb') as f:
                user_cfg = tomllib.load(f)
            cfg.update(user_cfg)
            cfg['_source'] = str(p)
            break
    cfg['work_dir'] = _expand(cfg['work_dir'])
    cfg['db_path']  = _expand(cfg['db_path'])
    return cfg


config = load_config()


# --------------------------------------------------------------------- pypeit CLI lookup
def pypeit_cli(name: str) -> str:
    """Return an absolute path to a pypeit (or python) CLI executable.

    PypeIt is expected to be ``pip install``-ed in the same environment
    as the running ``ngps_pipeline``.  Resolution order:

      1. Sibling of ``sys.executable`` -- the canonical place pip
         installs scripts (works for venv, conda env, system python,
         and pyenv installs).
      2. ``shutil.which(name)`` -- PATH lookup as a fallback.

    Raises ``FileNotFoundError`` if the CLI cannot be located."""
    sibling = Path(sys.executable).parent / name
    if sibling.exists():
        return str(sibling)
    on_path = shutil.which(name)
    if on_path:
        return on_path
    raise FileNotFoundError(
        f"Could not locate {name!r}.  Install pypeit in the same "
        f"environment as ngps_pipeline:\n"
        f"    pip install pypeit         # stock\n"
        f"    pip install -e PypeIt/     # our fork (dev install)\n"
        f"sys.executable: {sys.executable}"
    )


def python_cli() -> str:
    """The python interpreter we should spawn subprocesses with --
    always the one currently running, so subprocess inherits the same
    environment (pypeit imports, ngps_pipeline import, etc.)."""
    return sys.executable
