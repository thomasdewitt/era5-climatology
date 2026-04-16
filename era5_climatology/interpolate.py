from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone

import numpy as np
import xarray as xr
from tqdm import tqdm

from . import (
    CLIM_DIR,
    CLIMATOLOGY_SPAN,
    FINAL_PATH,
    G0,
    OROGRAPHY_PATH,
    TARGET_ALTITUDE_M,
    VARIABLES,
)

log = logging.getLogger("era5.interpolate")


def _clim_path(variable: str):
    stem = VARIABLES[variable][1]
    return CLIM_DIR / f"{stem}_monthly_{CLIMATOLOGY_SPAN}.nc"


def _load_inputs() -> xr.Dataset:
    """Load u, v, z monthly climatologies, return a merged dataset with level
    sorted pressure-descending (so geopotential height is monotonically ascending
    per column)."""
    paths = {v: _clim_path(v) for v in ("u_component_of_wind",
                                         "v_component_of_wind",
                                         "geopotential")}
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(f"missing {p}; run era5-climatology first")

    u = xr.open_dataset(paths["u_component_of_wind"])["u"]
    v = xr.open_dataset(paths["v_component_of_wind"])["v"]
    z = xr.open_dataset(paths["geopotential"])["z"]

    ds = xr.Dataset({"u": u, "v": v, "z": z})
    # Sort pressure descending → altitude ascending.
    ds = ds.sortby("level", ascending=False)
    return ds


def _interp_block(
    u: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    z_target: np.ndarray,
    h_surface: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-column linear interpolation from pressure onto altitude grid.

    u, v, h : (n_cols, n_lev) with h ascending along axis 1.
    z_target : (K,) ascending.
    h_surface : (n_cols,) terrain altitude; altitudes below this are masked NaN.
    Returns (u_out, v_out) of shape (n_cols, K).
    """
    n_lev = h.shape[1]

    # idx[c, k] = number of levels with h < z_target[k]  (upper-bracket index)
    idx = (h[:, None, :] < z_target[None, :, None]).sum(axis=-1)
    idx = np.clip(idx, 1, n_lev - 1)

    h_lo = np.take_along_axis(h, idx - 1, axis=1)
    h_hi = np.take_along_axis(h, idx,     axis=1)
    u_lo = np.take_along_axis(u, idx - 1, axis=1)
    u_hi = np.take_along_axis(u, idx,     axis=1)
    v_lo = np.take_along_axis(v, idx - 1, axis=1)
    v_hi = np.take_along_axis(v, idx,     axis=1)

    denom = h_hi - h_lo
    # denom never zero for a valid ERA5 column, but be safe.
    frac = np.where(denom != 0, (z_target[None, :] - h_lo) / denom, 0.0)
    u_out = u_lo + frac * (u_hi - u_lo)
    v_out = v_lo + frac * (v_hi - v_lo)

    below = z_target[None, :] < h_surface[:, None]
    u_out = np.where(below, np.nan, u_out).astype(np.float32)
    v_out = np.where(below, np.nan, v_out).astype(np.float32)
    return u_out, v_out


def _load_orography_height(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    """Load ERA5 surface orography as altitude (m), aligned to the given grid."""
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


def interpolate(ds: xr.Dataset, z_target: np.ndarray, lat_chunk: int = 30) -> xr.Dataset:
    n_month = ds.sizes["month"]
    n_lat = ds.sizes["latitude"]
    n_lon = ds.sizes["longitude"]
    n_lev = ds.sizes["level"]
    K = z_target.size

    u_out = np.empty((n_month, K, n_lat, n_lon), dtype=np.float32)
    v_out = np.empty((n_month, K, n_lat, n_lon), dtype=np.float32)

    # Geopotential height (m). Safe to keep float32; dataset is already float32.
    h_all = (ds["z"].values / np.float32(G0)).astype(np.float32)
    u_all = ds["u"].values
    v_all = ds["v"].values

    h_surface = _load_orography_height(ds["latitude"].values, ds["longitude"].values)
    log.info("orography loaded: surface altitude range [%.0f, %.0f] m",
             float(h_surface.min()), float(h_surface.max()))

    # Top-level guard: 1 hPa height should exceed 40 km globally. Warn if it doesn't.
    h_top_min = float(h_all[:, -1, :, :].min())
    if h_top_min < z_target[-1]:
        log.warning("highest pressure level reaches only %.0f m (< target top %.0f m); "
                    "values above will be linearly extrapolated",
                    h_top_min, z_target[-1])

    total_steps = n_month * ((n_lat + lat_chunk - 1) // lat_chunk)
    pbar = tqdm(total=total_steps, desc="interpolating")
    for m in range(n_month):
        for lat_start in range(0, n_lat, lat_chunk):
            lat_stop = min(lat_start + lat_chunk, n_lat)
            # slab shape: (n_lev, chunk, n_lon)  ->  reshape to (n_cols, n_lev)
            h_slab = h_all[m, :, lat_start:lat_stop, :]
            u_slab = u_all[m, :, lat_start:lat_stop, :]
            v_slab = v_all[m, :, lat_start:lat_stop, :]
            # move level last, then flatten (lat_chunk, lon) -> cols
            h_flat = np.moveaxis(h_slab, 0, -1).reshape(-1, n_lev)
            u_flat = np.moveaxis(u_slab, 0, -1).reshape(-1, n_lev)
            v_flat = np.moveaxis(v_slab, 0, -1).reshape(-1, n_lev)
            hs_flat = h_surface[lat_start:lat_stop, :].reshape(-1)

            u_res, v_res = _interp_block(u_flat, v_flat, h_flat, z_target, hs_flat)
            u_out[m, :, lat_start:lat_stop, :] = u_res.reshape(
                lat_stop - lat_start, n_lon, K).transpose(2, 0, 1)
            v_out[m, :, lat_start:lat_stop, :] = v_res.reshape(
                lat_stop - lat_start, n_lon, K).transpose(2, 0, 1)
            pbar.update(1)
    pbar.close()

    return xr.Dataset(
        {
            "u": (("month", "altitude", "latitude", "longitude"), u_out),
            "v": (("month", "altitude", "latitude", "longitude"), v_out),
        },
        coords={
            "month": ds["month"].values,
            "altitude": z_target.astype(np.int32),
            "latitude": ds["latitude"].values,
            "longitude": ds["longitude"].values,
        },
    )


def _apply_metadata(out: xr.Dataset) -> xr.Dataset:
    out["u"].attrs = {
        "units": "m s-1",
        "standard_name": "eastward_wind",
        "long_name": "eastward wind (zonal)",
    }
    out["v"].attrs = {
        "units": "m s-1",
        "standard_name": "northward_wind",
        "long_name": "northward wind (meridional)",
    }
    out["altitude"].attrs = {
        "units": "m",
        "standard_name": "geopotential_height",
        "long_name": "geopotential height (z / 9.80665)",
        "positive": "up",
    }
    out["month"].attrs = {"long_name": "calendar month"}
    out["latitude"].attrs = {"units": "degrees_north", "standard_name": "latitude"}
    out["longitude"].attrs = {"units": "degrees_east", "standard_name": "longitude"}
    out.attrs = {
        "title": "ERA5 monthly wind climatology on a 100 m altitude grid",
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
    return out


def write_output(ds: xr.Dataset, path) -> None:
    encoding = {
        "u": {"zlib": True, "complevel": 4, "shuffle": True,
              "chunksizes": (1, 50, ds.sizes["latitude"], ds.sizes["longitude"]),
              "_FillValue": np.float32(np.nan)},
        "v": {"zlib": True, "complevel": 4, "shuffle": True,
              "chunksizes": (1, 50, ds.sizes["latitude"], ds.sizes["longitude"]),
              "_FillValue": np.float32(np.nan)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)
    log.info("wrote %s (%.1f GB)", path, path.stat().st_size / 1e9)


def run(lat_chunk: int = 30) -> None:
    t0 = time.time()
    log.info("loading climatology inputs")
    ds = _load_inputs()
    z_target = np.asarray(TARGET_ALTITUDE_M, dtype=np.float32)
    log.info("interpolating to %d altitude levels (0-%d m, step %d m)",
             z_target.size, int(z_target[-1]), int(z_target[1] - z_target[0]))
    out = interpolate(ds, z_target, lat_chunk=lat_chunk)
    out = _apply_metadata(out)
    write_output(out, FINAL_PATH)
    log.info("finished in %.1f min", (time.time() - t0) / 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Interpolate ERA5 climatology to altitude grid.")
    parser.add_argument("--lat-chunk", type=int, default=30,
                        help="Latitudes per chunk (memory/speed knob; default 30).")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    run(lat_chunk=args.lat_chunk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
