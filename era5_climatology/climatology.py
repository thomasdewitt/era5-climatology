from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import xarray as xr
from tqdm import tqdm

from . import CLIM_DIR, CLIMATOLOGY_SPAN, RAW_DIR, VARIABLES, WIND_VARIABLES, YEARS

log = logging.getLogger("era5.climatology")

CANONICAL_DIMS = ("time", "isobaricInhPa", "latitude", "longitude")


def _open_grib(path: Path) -> xr.Dataset:
    return xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={"indexpath": ""},
    )


def clim_path(variable: str) -> Path:
    stem = VARIABLES[variable][1]
    return CLIM_DIR / f"{stem}_monthly_{CLIMATOLOGY_SPAN}.nc"


def build_one(variable: str, years: list[int]) -> Path:
    short_name, stem = VARIABLES[variable]
    out = clim_path(variable)
    if out.exists():
        log.info("skip (already have) %s", out.name)
        return out

    CLIM_DIR.mkdir(parents=True, exist_ok=True)

    accum: np.ndarray | None = None
    template: xr.DataArray | None = None
    t0 = time.time()

    for year in tqdm(years, desc=f"accumulating {variable}"):
        path = RAW_DIR / f"{stem}_{year}.grib"
        if not path.exists():
            raise FileNotFoundError(f"missing raw file {path}; run era5-download first")

        with _open_grib(path) as ds:
            da = ds[short_name].transpose(*CANONICAL_DIMS)
            # transpose() normalises dim order but NOT coordinate order.
            # Positional accumulation is only safe if every file has identical
            # coord values on every non-time axis. Enforce a canonical order:
            da = da.sortby("isobaricInhPa", ascending=False)  # 1000 → 1 hPa
            da = da.sortby("latitude",      ascending=False)  # 90 → -90
            da = da.sortby("longitude",     ascending=True)   # 0 → 359.75
            arr = da.values  # (12, 37, 721, 1440)
            if arr.shape[0] != 12:
                raise ValueError(f"{path}: expected 12 months, got {arr.shape[0]}")
            if accum is None:
                accum = np.zeros(arr.shape, dtype=np.float64)
                template = da
            else:
                if arr.shape != accum.shape:
                    raise ValueError(f"{path}: shape {arr.shape} != {accum.shape}")
                for dim in ("isobaricInhPa", "latitude", "longitude"):
                    if not np.array_equal(da[dim].values, template[dim].values):
                        raise ValueError(
                            f"{path}: {dim} coord differs from first year; "
                            "positional accumulation would corrupt results"
                        )
            accum += arr

    assert accum is not None and template is not None
    mean = (accum / len(years)).astype(np.float32)

    month_coord = np.arange(1, 13, dtype=np.int8)
    da_out = xr.DataArray(
        mean,
        dims=("month", "level", "latitude", "longitude"),
        coords={
            "month": month_coord,
            "level": template["isobaricInhPa"].values.astype(np.int32),
            "latitude": template["latitude"].values,
            "longitude": template["longitude"].values,
        },
        name=short_name,
        attrs={
            "long_name": template.attrs.get("long_name", short_name),
            "units": template.attrs.get("units", ""),
            "source": "ERA5 monthly means on pressure levels",
            "climatology_years": f"{years[0]}-{years[-1]}",
            "n_years": len(years),
        },
    )
    da_out["level"].attrs = {"units": "hPa", "long_name": "pressure level",
                             "positive": "down"}
    da_out["month"].attrs = {"long_name": "calendar month"}
    da_out["latitude"].attrs = {"units": "degrees_north", "standard_name": "latitude"}
    da_out["longitude"].attrs = {"units": "degrees_east", "standard_name": "longitude"}

    ds_out = da_out.to_dataset()
    encoding = {short_name: {"zlib": True, "complevel": 4, "shuffle": True,
                             "dtype": "float32"}}
    ds_out.to_netcdf(out, engine="netcdf4", encoding=encoding)
    log.info("wrote %s (%.1f MB) in %.1f min",
             out.name, out.stat().st_size / 1e6, (time.time() - t0) / 60)
    return out


def run(variables: list[str], years: list[int]) -> None:
    for v in variables:
        build_one(v, years)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Average ERA5 monthly means into a climatology.")
    parser.add_argument("--vars", nargs="+", choices=list(VARIABLES),
                        default=list(WIND_VARIABLES))
    parser.add_argument("--years", nargs="+", type=int, default=YEARS)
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
