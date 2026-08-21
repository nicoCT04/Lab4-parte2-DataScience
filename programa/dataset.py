"""Lab 4 - Part 2: build a pixel-level ML dataset from the Part I rasters.

Each Sentinel-2 GeoTIFF (from Part I) stores 5 bands in this order:
    B03, B04, B05, B08, SCL   (reflectance scaled 0-10000, int16, NoData -32768)

This module turns the rasters into a tidy table where every row is one valid
water observation inside a lake, carrying its coordinates, date, lake, spectral
bands, spectral indices and the cyanobacteria proxy (chlorophyll-a).

The index formulas are the same ones used in Part I (programa/indices.py):
    NDVI = (B08 - B04) / (B08 + B04)
    NDWI = (B03 - B08) / (B03 + B08)
    NDCI = (B05 - B04) / (B05 + B04)
    chla = 826.57*NDCI^3 - 176.43*NDCI^2 + 19*NDCI + 4.071   (ug/L)
"""

from pathlib import Path
import re
import zlib

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform
from scipy import ndimage

# --- Raster layout (matches Part I) ----------------------------------------
BAND_INDEX = {"B03": 1, "B04": 2, "B05": 3, "B08": 4, "SCL": 5}
SCL_WATER = 6          # Scene Classification: water
NODATA = -32768        # reflectance NoData
SIGNAL_MIN = 100       # min (B04+B05) DN for NDCI to be meaningful
HIGH_CHLA = 30.0       # ug/L cut point for a high-bloom pixel (see notebook, Ej 2)

# --- Sampling --------------------------------------------------------------
# One Atitlan image alone holds ~1.2M water pixels, so ~22 images would produce
# tens of millions of rows. We take a reproducible random sample per image to
# keep the dataset workable while preserving the spatial/temporal spread.
MAX_PER_IMAGE = 4000
RANDOM_SEED = 42

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
# Prefer a local data/ folder; fall back to the Part I repo next to this one.
_LOCAL_DATA = ROOT / "data"
_PARTI_DATA = ROOT.parent / "Lab4-DataScience" / "data"
DATA_DIR = _LOCAL_DATA if any(_LOCAL_DATA.glob("*.tif")) else _PARTI_DATA
OUT_DIR = ROOT / "outputs"


def _safe_ratio(num, den):
    den = np.where(den == 0, np.nan, den)
    return num / den


def parse_name(path):
    """'atitlan_2025-01-18.tif' -> ('atitlan', '2025-01-18')."""
    m = re.match(r"(?P<lake>[a-z]+)_(?P<date>\d{4}-\d{2}-\d{2})", Path(path).stem)
    return m.group("lake"), m.group("date")


def list_images(data_dir=None):
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    return sorted(data_dir.glob("*.tif"))


def _lake_masks(paths):
    """Largest persistent water component per lake, excluding nearby ponds."""
    unions = {}
    for path in paths:
        lake, _ = parse_name(path)
        with rasterio.open(path) as src:
            water = src.read(BAND_INDEX["SCL"]) == SCL_WATER
        unions[lake] = water if lake not in unions else (unions[lake] | water)

    masks = {}
    structure = np.ones((3, 3), dtype="int8")
    for lake, water in unions.items():
        labels, count = ndimage.label(water, structure=structure)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        masks[lake] = labels == sizes.argmax() if count else water
    return masks


def _pixel_table(path, max_per_image=MAX_PER_IMAGE, seed=RANDOM_SEED, lake_mask=None):
    """Extract one image into a DataFrame of valid water observations."""
    lake, date = parse_name(path)
    with rasterio.open(path) as src:
        arr = src.read().astype("float32")          # (5, H, W)
        transform, crs = src.transform, src.crs
    b03, b04, b05, b08, scl = arr

    nodata = ((b03 == NODATA) | (b04 == NODATA) |
              (b05 == NODATA) | (b08 == NODATA))
    water = (scl == SCL_WATER) & (~nodata)          # water, cloud/land out
    if lake_mask is not None:
        water &= lake_mask                           # exclude nearby ponds
    rows, cols = np.where(water)
    if rows.size == 0:
        return pd.DataFrame()

    # Reproducible per-image subsample.
    if rows.size > max_per_image:
        # Python's built-in hash changes between interpreter processes. CRC32
        # keeps the same sample on every machine and notebook execution.
        image_seed = seed + zlib.crc32(path.stem.encode("utf-8")) % 10_000
        rng = np.random.default_rng(image_seed)
        keep = rng.choice(rows.size, size=max_per_image, replace=False)
        rows, cols = rows[keep], cols[keep]

    # Reflectance floored at 0 (dark water can go slightly negative).
    g = np.maximum(b03[rows, cols], 0.0)
    r = np.maximum(b04[rows, cols], 0.0)
    re_ = np.maximum(b05[rows, cols], 0.0)
    nir = np.maximum(b08[rows, cols], 0.0)

    # Where both bands are 0 (very dark water) the ratio is undefined; treat it
    # as 0 (no spectral contrast) so the dataset has no missing values.
    ndvi = np.nan_to_num(np.clip(_safe_ratio(nir - r, nir + r), -1, 1), nan=0.0)
    ndwi = np.nan_to_num(np.clip(_safe_ratio(g - nir, g + nir), -1, 1), nan=0.0)
    signal = (r + re_) >= SIGNAL_MIN
    ndci = np.clip(np.where(signal, _safe_ratio(re_ - r, re_ + r), -1.0), -1, 1)
    chla = np.maximum(826.57 * ndci**3 - 176.43 * ndci**2 + 19 * ndci + 4.071, 0.0)

    # Pixel-center coordinates in the raster CRS (EPSG:32615, metres).
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    xs, ys = np.asarray(xs), np.asarray(ys)
    lon, lat = warp_transform(crs, "EPSG:4326", xs, ys)

    return pd.DataFrame({
        "lake": lake,
        "date": pd.to_datetime(date),
        "row": rows.astype("int32"),
        "col": cols.astype("int32"),
        "x_utm": xs.astype("float64"),
        "y_utm": ys.astype("float64"),
        "lon": np.asarray(lon, dtype="float64"),
        "lat": np.asarray(lat, dtype="float64"),
        "B03": g, "B04": r, "B05": re_, "B08": nir,
        "NDVI": ndvi.astype("float32"),
        "NDWI": ndwi.astype("float32"),
        "NDCI": ndci.astype("float32"),
        "chla": chla.astype("float32"),
    })


def build_dataset(data_dir=None, max_per_image=MAX_PER_IMAGE, seed=RANDOM_SEED):
    """Concatenate every image into one ML-ready DataFrame of water pixels."""
    paths = list_images(data_dir)
    masks = _lake_masks(paths)
    frames = [_pixel_table(p, max_per_image, seed, masks[parse_name(p)[0]]) for p in paths]
    frames = [f for f in frames if not f.empty]
    df = pd.concat(frames, ignore_index=True)
    df["month"] = df["date"].dt.month.astype("int16")
    return df


def add_target(df, threshold=HIGH_CHLA):
    """Ej 2: binary response. 1 = high cyanobacteria presence, else 0."""
    df = df.copy()
    df["high_bloom"] = (df["chla"] > threshold).astype("int8")
    return df


# --- Ej 3: predictor selection ---------------------------------------------
# Every variable in the construction chain of the target is excluded to avoid
# leakage, direct or indirect:
#   chla   -> defines the target (chla > 30)
#   NDCI   -> defines chla
#   B04,B05-> build NDCI
#   NDVI   -> embeds B04, so it still carries the target's construction signal
# Keeping any of them lets the model reconstruct the target (ROC-AUC ~ 1.0).
# The leakage-free predictors below use only bands/indices outside that chain.
TARGET = "high_bloom"
LEAKAGE = ["chla", "NDCI", "B04", "B05", "NDVI"]
ID_COLS = ["lake", "date", "row", "col", "x_utm", "y_utm", "lon", "lat"]
SPECTRAL = ["B03", "B08", "NDWI"]
SPATIAL = ["month"]
PREDICTORS = SPECTRAL + SPATIAL


def predictor_matrix(df):
    """Return (X, y) using the leakage-safe predictor set."""
    return df[PREDICTORS].copy(), df[TARGET].copy()


if __name__ == "__main__":
    print(f"Reading rasters from: {DATA_DIR}")
    df = add_target(build_dataset())
    print(f"Rows: {len(df):,} | columns: {list(df.columns)}")
    print(df.groupby('lake')['high_bloom'].agg(['size', 'mean']))
