from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLIM_DIR = DATA_DIR / "climatology"

OROGRAPHY_PATH = RAW_DIR / "orography.grib"
OROGRAPHY_DATASET = "reanalysis-era5-single-levels-monthly-means"

YEARS = list(range(1995, 2026))

# CDS variable name -> (cfgrib shortName in decoded GRIB, short filename stem)
VARIABLES = {
    "u_component_of_wind":                 ("u",    "u"),
    "v_component_of_wind":                 ("v",    "v"),
    "geopotential":                        ("z",    "z"),
    "temperature":                         ("t",    "t"),
    "specific_humidity":                   ("q",    "q"),
    "specific_cloud_ice_water_content":    ("ciwc", "ciwc"),
    "specific_cloud_liquid_water_content": ("clwc", "clwc"),
    "specific_rain_water_content":         ("crwc", "crwc"),
    "specific_snow_water_content":         ("cswc", "cswc"),
}

# Variables re-projected onto the altitude grid. Geopotential is the vertical
# coordinate itself, so interpolating it back onto altitude is redundant.
INTERPOLATE_VARIABLES = tuple(v for v in VARIABLES if v != "geopotential")

PRESSURE_LEVELS = [
    "1000", "975", "950", "925", "900", "875", "850", "825", "800", "775",
    "750", "700", "650", "600", "550", "500", "450", "400", "350", "300",
    "250", "225", "200", "175", "150", "125", "100",
    "70", "50", "30", "20", "10", "7", "5", "3", "2", "1",
]

MONTHS = [f"{m:02d}" for m in range(1, 13)]

G0 = 9.80665  # m/s^2, standard gravity for geopotential-height conversion

# Target altitude grid (0 to 40000 m inclusive, 100 m spacing)
TARGET_ALTITUDE_M = list(range(0, 40001, 100))  # 401 levels

CLIMATOLOGY_SPAN = f"{YEARS[0]}-{YEARS[-1]}"


def final_path(stem: str) -> Path:
    """Location of the altitude-interpolated climatology NetCDF for one variable."""
    return DATA_DIR / f"era5_{stem}_climatology_{CLIMATOLOGY_SPAN}.nc"
