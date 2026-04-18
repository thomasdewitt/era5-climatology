from __future__ import annotations

import argparse
import logging
import sys

from . import YEARS, VARIABLES, WIND_VARIABLES
from . import climatology, download, interpolate, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the full ERA5 climatology pipeline end-to-end.")
    parser.add_argument("--skip", nargs="+",
                        choices=["download", "climatology", "interpolate", "verify"],
                        default=[],
                        help="Stages to skip (use when a stage has already run).")
    parser.add_argument("--lat-chunk", type=int, default=30)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if "download" not in args.skip:
        download.run(list(VARIABLES), YEARS)
    if "climatology" not in args.skip:
        climatology.run(list(WIND_VARIABLES), YEARS)
    if "interpolate" not in args.skip:
        interpolate.run(lat_chunk=args.lat_chunk)
    if "verify" not in args.skip:
        if not verify.run():
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
