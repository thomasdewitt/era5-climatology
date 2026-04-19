from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr
from tqdm import tqdm

from . import (
    CLIM_DIR,
    CLIMATOLOGY_SPAN,
    G0,
    INTERPOLATE_VARIABLES,
    OROGRAPHY_PATH,
    TARGET_ALTITUDE_M,
    VARIABLES,
    final_path,
)

log = logging.getLogger("era5.interpolate")


def _clim_path(variable: str) -> Path:
    stem = VARIABLES[variable][1]
    return CLIM_DIR / f"{stem}_monthly_{CLIMATOLOGY_SPAN}.nc"


def _open_clim(variable: str) -> xr.DataArray:
    path = _clim_path(variable)
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run era5-climatology first")
    short = VARIABLES[variable][0]
    return xr.open_dataset(path)[short].sortby("level", ascending=False)


def _interp_block(
    f: np.ndarray,
    h: np.ndarray,
    z_target: np.ndarray,
    h_surface: np.ndarray,
) -> np.ndarray:
    """Per-column linear interpolation of one scalar field from pressure onto altitude.

    f, h      : (n_cols, n_lev) with h ascending along axis 1.
    z_target  : (K,) ascending altitude grid.
    h_surface : (n_cols,) terrain altitude; values below surface are NaN.
    """
    n_lev = h.shape[1]
    idx = (h[:, None, :] < z_target[None, :, None]).sum(axis=-1)
    idx = np.clip(idx, 1, n_lev - 1)
    h_lo = np.take_along_axis(h, idx - 1, axis=1)
    h_hi = np.take_along_axis(h, idx,     axis=1)
    f_lo = np.take_along_axis(f, idx - 1, axis=1)
    f_hi = np.take_along_axis(f, idx,     axis=1)
    denom = h_hi - h_lo
    frac = np.where(denom != 0, (z_target[None, :] - h_lo) / denom, 0.0)
    f_out = f_lo + frac * (f_hi - f_lo)
    below = z_target[None, :] < h_surface[:, None]
    return np.where(below, np.nan, f_out).astype(np.float32)


def _load_orography_height(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    if not OROGRAPHY_PATH.exists():
        raise FileNotFoundError(
            f"{OROGRAPHY_PATH} not found; run era5-download to fetch it")
    ds = xr.open_dataset(OROGRAPHY_PATH, engine="cfgrib",
                         backend_kwargs={"indexpath": ""})
    z_surf = ds["z"]
    for drop_dim in ("time", "number", "step", "valid_time"):
        if drop_dim in z_surf.dims:
            z_surf = z_surf.isel({drop_dim: 0}, drop=True)
    z_surf = z_surf.sortby("latitude", ascending=False).sortby("longitude",
                                                                ascending=True)
    if not np.array_equal(z_surf["latitude"].values, latitudes):
        raise ValueError("orography latitude grid does not match climatology")
    if not np.array_equal(z_surf["longitude"].values, longitudes):
        raise ValueError("orography longitude grid does not match climatology")
    return (z_surf.values.astype(np.float32) / np.float32(G0))


def interpolate_one(
    values: np.ndarray,
    h_all: np.ndarray,
    h_surface: np.ndarray,
    z_target: np.ndarray,
    lat_chunk: int,
    desc: str = "interpolating",
) -> np.ndarray:
    """Interpolate one variable's (n_month, n_lev, n_lat, n_lon) pressure-level array
    onto the target altitude grid. Returns float32 (n_month, K, n_lat, n_lon)."""
    n_month, n_lev, n_lat, n_lon = values.shape
    K = z_target.size
    out = np.empty((n_month, K, n_lat, n_lon), dtype=np.float32)

    total_steps = n_month * ((n_lat + lat_chunk - 1) // lat_chunk)
    pbar = tqdm(total=total_steps, desc=desc)
    for m in range(n_month):
        for lat_start in range(0, n_lat, lat_chunk):
            lat_stop = min(lat_start + lat_chunk, n_lat)
            h_slab = h_all[m, :, lat_start:lat_stop, :]
            f_slab = values[m, :, lat_start:lat_stop, :]
            h_flat = np.moveaxis(h_slab, 0, -1).reshape(-1, n_lev)
            f_flat = np.moveaxis(f_slab, 0, -1).reshape(-1, n_lev)
            hs_flat = h_surface[lat_start:lat_stop, :].reshape(-1)
            f_res = _interp_block(f_flat, h_flat, z_target, hs_flat)
            out[m, :, lat_start:lat_stop, :] = f_res.reshape(
                lat_stop - lat_start, n_lon, K).transpose(2, 0, 1)
            pbar.update(1)
    pbar.close()
    return out


def _build_dataset(
    short: str,
    values: np.ndarray,
    months: np.ndarray,
    z_target: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    source_attrs: dict,
) -> xr.Dataset:
    ds = xr.Dataset(
        {short: (("month", "altitude", "latitude", "longitude"), values)},
        coords={
            "month": months,
            "altitude": z_target.astype(np.int32),
            "latitude": latitudes,
            "longitude": longitudes,
        },
    )
    long_name = source_attrs.get("long_name", short)
    ds[short].attrs = {
        "units": source_attrs.get("units", ""),
        "long_name": long_name,
    }
    ds["altitude"].attrs = {
        "units": "m",
        "standard_name": "geopotential_height",
        "long_name": "geopotential height (z / 9.80665)",
        "positive": "up",
    }
    ds["month"].attrs = {"long_name": "calendar month"}
    ds["latitude"].attrs = {"units": "degrees_north", "standard_name": "latitude"}
    ds["longitude"].attrs = {"units": "degrees_east", "standard_name": "longitude"}
    ds.attrs = {
        "title": f"ERA5 monthly {long_name} climatology on a 100 m altitude grid",
        "source": f"ERA5 reanalysis monthly means on pressure levels, {CLIMATOLOGY_SPAN}",
        "institution": "ECMWF / Copernicus Climate Change Service (C3S)",
        "references": "Hersbach et al. (2020), doi:10.1002/qj.3803",
        "Conventions": "CF-1.10",
        "history": f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
                   f"created by era5_climatology.interpolate",
        "interpolation_method": "per-column linear in geopotential height "
                                "(z / 9.80665); altitudes below ERA5 surface "
                                "orography masked NaN",
    }
    return ds


def _write_output(ds: xr.Dataset, path: Path, short: str) -> None:
    encoding = {
        short: {"zlib": True, "complevel": 4, "shuffle": True,
                "chunksizes": (1, 50, ds.sizes["latitude"], ds.sizes["longitude"]),
                "_FillValue": np.float32(np.nan)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)
    log.info("wrote %s (%.2f GB)", path, path.stat().st_size / 1e9)


def run(
    variables: list[str] | tuple[str, ...] | None = None,
    lat_chunk: int = 30,
    overwrite: bool = False,
) -> None:
    t0 = time.time()
    variables = list(variables) if variables is not None else list(INTERPOLATE_VARIABLES)

    log.info("loading geopotential climatology as vertical coordinate")
    z_da = _open_clim("geopotential")
    h_all = (z_da.values / np.float32(G0)).astype(np.float32)
    latitudes = z_da["latitude"].values
    longitudes = z_da["longitude"].values
    months = z_da["month"].values
    levels = z_da["level"].values
    z_target = np.asarray(TARGET_ALTITUDE_M, dtype=np.float32)

    h_surface = _load_orography_height(latitudes, longitudes)
    log.info("orography loaded: surface altitude range [%.0f, %.0f] m",
             float(h_surface.min()), float(h_surface.max()))
    h_top_min = float(h_all[:, -1, :, :].min())
    if h_top_min < z_target[-1]:
        log.warning("highest pressure level reaches only %.0f m (< target top %.0f m); "
                    "values above will be linearly extrapolated",
                    h_top_min, z_target[-1])
    log.info("interpolating to %d altitude levels (0-%d m, step %d m)",
             z_target.size, int(z_target[-1]), int(z_target[1] - z_target[0]))

    for var in variables:
        short = VARIABLES[var][0]
        out_path = final_path(short)
        if out_path.exists() and not overwrite:
            log.info("skip (already have) %s", out_path.name)
            continue
        log.info("interpolating %s (%s) -> %s", var, short, out_path.name)
        da_src = _open_clim(var)
        if not np.array_equal(da_src["latitude"].values, latitudes):
            raise ValueError(f"{var}: latitude grid differs from z climatology")
        if not np.array_equal(da_src["longitude"].values, longitudes):
            raise ValueError(f"{var}: longitude grid differs from z climatology")
        if not np.array_equal(da_src["level"].values, levels):
            raise ValueError(f"{var}: pressure-level grid differs from z climatology")

        values = da_src.values
        out = interpolate_one(values, h_all, h_surface, z_target, lat_chunk,
                              desc=f"interp {short}")
        ds_out = _build_dataset(short, out, months, z_target, latitudes,
                                longitudes, dict(da_src.attrs))
        _write_output(ds_out, out_path, short)
        del values, out, ds_out

    log.info("finished in %.1f min", (time.time() - t0) / 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interpolate ERA5 climatology to altitude grid (one file per variable).")
    parser.add_argument("--vars", nargs="+", choices=list(INTERPOLATE_VARIABLES),
                        default=list(INTERPOLATE_VARIABLES),
                        help="Variables to interpolate (default: all non-geopotential).")
    parser.add_argument("--lat-chunk", type=int, default=30,
                        help="Latitudes per chunk (memory/speed knob; default 30).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Rewrite existing output files instead of skipping them.")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    run(variables=args.vars, lat_chunk=args.lat_chunk, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
