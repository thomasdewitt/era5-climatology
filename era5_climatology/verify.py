from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from . import (
    CLIM_DIR,
    CLIMATOLOGY_SPAN,
    G0,
    REPO_ROOT,
    VARIABLES,
    final_path,
)

log = logging.getLogger("era5.verify")

VERIFY_DIR = REPO_ROOT / "verify"


def _open_final() -> xr.Dataset:
    path = final_path("u")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run era5-interpolate first")
    return xr.open_dataset(path)


def _open_pressure_climatology() -> xr.Dataset:
    """Load the intermediate monthly pressure-level climatology, sorted altitude-ascending."""
    paths = {short: CLIM_DIR / f"{short}_monthly_{CLIMATOLOGY_SPAN}.nc"
             for short in ("u", "v", "z")}
    ds = xr.Dataset(
        {short: xr.open_dataset(p)[short] for short, p in paths.items()}
    )
    return ds.sortby("level", ascending=False)


def plot_zonal_u(ds: xr.Dataset, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for month, label in [(1, "Jan"), (7, "Jul")]:
        u = ds["u"].sel(month=month).mean("longitude")  # (altitude, latitude)
        fig, ax = plt.subplots(figsize=(10, 6))
        alt_km = ds["altitude"].values / 1000.0
        cs = ax.contourf(
            ds["latitude"].values,
            alt_km,
            u.values,
            levels=np.arange(-60, 61, 5),
            cmap="RdBu_r",
            extend="both",
        )
        ax.contour(ds["latitude"].values, alt_km, u.values,
                   levels=[0], colors="k", linewidths=0.5)
        ax.set_xlabel("Latitude (°N)")
        ax.set_ylabel("Altitude (km)")
        ax.set_ylim(0, 40)
        ax.set_title(f"ERA5 climatology {CLIMATOLOGY_SPAN}: zonal-mean u, {label}")
        cbar = fig.colorbar(cs, ax=ax)
        cbar.set_label("m s-1")
        path = out_dir / f"zonal_u_{label.lower()}.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        log.info("wrote %s", path)


def check_grid_point_exactness(
    final: xr.Dataset, pclim: xr.Dataset, month: int = 1, lat: float = 40.0, lon: float = 0.0
) -> bool:
    """At a column, take h(500 hPa); verify u interpolated from the final output at that
    altitude matches u(500 hPa) from the pressure-level climatology within tolerance."""
    col_p = pclim.sel(month=month, latitude=lat, longitude=lon, method="nearest")
    col_f = final.sel(month=month, latitude=lat, longitude=lon, method="nearest")

    h_500 = float(col_p["z"].sel(level=500).values / G0)
    u_500 = float(col_p["u"].sel(level=500).values)

    # Final output is on a 100 m grid; linear-interp within the output at h_500.
    alt = col_f["altitude"].values.astype(float)
    u_alt = col_f["u"].values
    u_at_h500 = float(np.interp(h_500, alt, u_alt))

    # Bound: interpolation error of a linear scheme on smooth u at ~100 m grid spacing
    # should be well below 1 m/s in the free atmosphere.
    err = abs(u_at_h500 - u_500)
    ok = err < 1.0
    log.info("grid-point exactness @ month=%d lat=%.2f lon=%.2f: h(500hPa)=%.1f m, "
             "u(500hPa)=%.3f, u_interp=%.3f, err=%.3f m/s -> %s",
             month, lat, lon, h_500, u_500, u_at_h500, err, "PASS" if ok else "FAIL")
    return ok


def check_orographic_mask(final: xr.Dataset) -> bool:
    """Low-altitude bins over high terrain must be NaN."""
    cases = [
        ("Himalayas (Everest)",   1, 27.98,  86.92, 3000.0),  # surface ≳ 4 km
        ("Antarctic plateau",     7, -80.00,  0.00, 2000.0),  # surface ≳ 2.5 km
    ]
    ok_all = True
    for name, month, lat, lon, min_masked_to in cases:
        col = final.sel(month=month, latitude=lat, longitude=lon, method="nearest")
        low = col["u"].sel(altitude=slice(0, min_masked_to)).values
        below = np.isnan(low)
        # Find the first non-NaN bin (inferred surface):
        full = col["u"].values
        alt = col["altitude"].values
        first_valid = np.argmax(~np.isnan(full)) if np.any(~np.isnan(full)) else -1
        inferred = alt[first_valid] if first_valid >= 0 else None
        ok = bool(below.all())
        ok_all &= ok
        log.info("orographic mask @ %s (lat=%.2f, lon=%.2f, month=%d): "
                 "all NaN below %.0f m -> %s; inferred surface ≈ %s m",
                 name, lat, lon, month, min_masked_to, "PASS" if ok else "FAIL", inferred)
    return ok_all


def run(out_dir: Path = VERIFY_DIR) -> bool:
    final = _open_final()
    pclim = _open_pressure_climatology()
    log.info("final dataset: %s", dict(final.sizes))
    plot_zonal_u(final, out_dir)
    ok1 = check_grid_point_exactness(final, pclim)
    ok2 = check_orographic_mask(final)
    all_ok = ok1 and ok2
    log.info("verify overall: %s", "PASS" if all_ok else "FAIL")
    return all_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify final ERA5 climatology output.")
    parser.add_argument("--out-dir", type=Path, default=VERIFY_DIR,
                        help=f"Directory for sanity plots (default {VERIFY_DIR}).")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ok = run(args.out_dir)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
