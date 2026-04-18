from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cdsapi

from . import (
    MONTHS,
    OROGRAPHY_DATASET,
    OROGRAPHY_PATH,
    PRESSURE_LEVELS,
    RAW_DIR,
    VARIABLES,
    YEARS,
)

DATASET = "reanalysis-era5-pressure-levels-monthly-means"
RETRY_DELAYS = (60, 300, 900)  # exponential-ish backoff on transient errors

log = logging.getLogger("era5.download")


def grib_path(variable: str, year: int) -> Path:
    stem = VARIABLES[variable][1]
    return RAW_DIR / f"{stem}_{year}.grib"


def _is_complete(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        import cfgrib  # local import so download.py can run before cfgrib is healthy

        cfgrib.open_file(str(path))
        return True
    except Exception as exc:
        log.warning("existing file %s failed cfgrib open (%s); will re-download", path, exc)
        return False


def _build_request(variable: str, year: int) -> dict:
    return {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": [variable],
        "pressure_level": PRESSURE_LEVELS,
        "year": [str(year)],
        "month": MONTHS,
        "time": ["00:00"],
        "data_format": "grib",
        "download_format": "unarchived",
    }


def _is_client_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    # CDS client errors (400-class) should fail loud — bad request, unaccepted license, etc.
    return "400" in msg or "403" in msg or "license" in msg or "not accepted" in msg


def download_one(client: cdsapi.Client, variable: str, year: int) -> None:
    target = grib_path(variable, year)
    if _is_complete(target):
        log.info("skip (already have) %s", target.name)
        return

    part = target.with_suffix(target.suffix + ".part")
    if part.exists():
        part.unlink()

    request = _build_request(variable, year)
    log.info("request %s / %d -> %s", variable, year, target.name)

    last_exc: Exception | None = None
    for attempt, delay in enumerate([0, *RETRY_DELAYS]):
        if delay:
            log.warning("retry %d/%d after %ds", attempt, len(RETRY_DELAYS), delay)
            time.sleep(delay)
        try:
            client.retrieve(DATASET, request).download(str(part))
            part.rename(target)
            log.info("done  %s (%.1f MB)", target.name, target.stat().st_size / 1e6)
            return
        except Exception as exc:
            last_exc = exc
            if _is_client_error(exc):
                log.error("client error (not retrying): %s", exc)
                raise
            log.warning("transient error: %s", exc)
            if part.exists():
                part.unlink()
    assert last_exc is not None
    raise last_exc


def download_orography(client: cdsapi.Client) -> None:
    """Fetch ERA5 static surface geopotential (orography) once. Used later as the
    mask reference for below-ground altitudes, because the pressure-level product
    fills below-surface levels with extrapolated (unphysical) values."""
    if OROGRAPHY_PATH.exists() and OROGRAPHY_PATH.stat().st_size > 0:
        log.info("skip (already have) %s", OROGRAPHY_PATH.name)
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    part = OROGRAPHY_PATH.with_suffix(OROGRAPHY_PATH.suffix + ".part")
    if part.exists():
        part.unlink()
    request = {
        "product_type": ["monthly_averaged_reanalysis"],
        "variable": ["geopotential"],
        "year": ["2000"],
        "month": ["01"],
        "time": ["00:00"],
        "data_format": "grib",
        "download_format": "unarchived",
    }
    log.info("fetching ERA5 surface geopotential (orography)")
    client.retrieve(OROGRAPHY_DATASET, request).download(str(part))
    part.rename(OROGRAPHY_PATH)
    log.info("done  %s (%.1f MB)", OROGRAPHY_PATH.name,
             OROGRAPHY_PATH.stat().st_size / 1e6)


def run(variables: list[str], years: list[int]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    download_orography(client)
    tasks = [(v, y) for v in variables for y in years]
    log.info("queued %d (variable, year) tasks", len(tasks))
    t0 = time.time()
    for i, (v, y) in enumerate(tasks, 1):
        log.info("[%d/%d] %s %d", i, len(tasks), v, y)
        download_one(client, v, y)
    log.info("all done in %.1f min", (time.time() - t0) / 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download ERA5 pressure-level monthly means.")
    parser.add_argument("--vars", nargs="+", choices=list(VARIABLES),
                        default=list(VARIABLES),
                        help="Variables to download (default: all registered variables).")
    parser.add_argument("--years", nargs="+", type=int, default=YEARS,
                        help=f"Years to download (default: {YEARS[0]}-{YEARS[-1]}).")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    run(args.vars, args.years)
    return 0


if __name__ == "__main__":
    sys.exit(main())
