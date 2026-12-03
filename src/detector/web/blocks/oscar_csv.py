import logging
import re

import pandas as pd

OSCAR_COLUMNS = [
    "tile_id",
    "tray_id",
    "tab_id",
    "x_grid",
    "y_grid",
    "species",
    "tab_processed",
    "coral_count",
    "OCTAV_pass",
]
OSCAR_PASS_THRESHOLD = 1
# OSCAR expects a fixed 20 x 20 grid (x_grid, y_grid in 0..19) = 400 rows
OSCAR_GRID_SIZE = (20, 20)


def build_oscar_csv(
    detect_tabs_df: pd.DataFrame, threshold: int = OSCAR_PASS_THRESHOLD
) -> str:
    """Convert a Detect-Tabs dataframe into the OSCAR-ready CSV (same rules as CGRAS_to_OSCAR.html).

    Tab indices are 0-based (x_grid, y_grid and tab_id start at 0) and the output is padded
    to the full OSCAR_GRID_SIZE grid; grid positions without a tab get a coral_count of 0.
    """
    tile_id = str(detect_tabs_df["tile_id"].iloc[0]) if len(detect_tabs_df) else ""
    # strip a leading date-code prefix such as "2025Dec-"
    tile_id = re.sub(r"^\d{4}[A-Za-z]{3}-", "", tile_id)
    species = detect_tabs_df["species"].iloc[0] if len(detect_tabs_df) else ""

    counts = (
        pd.DataFrame(
            {
                "x_grid": detect_tabs_df["tab_xindex"].astype(int),
                "y_grid": detect_tabs_df["tab_yindex"].astype(int),
                "coral_count": (
                    detect_tabs_df["ALIVE_CORAL"].fillna(0).astype(int)
                    if "ALIVE_CORAL" in detect_tabs_df.columns
                    else 0
                ),
            }
        )
        .groupby(["x_grid", "y_grid"])["coral_count"]
        .sum()
    )

    ncols, nrows = OSCAR_GRID_SIZE
    grid_index = pd.MultiIndex.from_tuples(
        [(x, y) for y in range(nrows) for x in range(ncols)], names=["x_grid", "y_grid"]
    )
    count = counts.reindex(grid_index, fill_value=0).astype(int)

    dropped = counts.index.difference(grid_index)
    if len(dropped):
        logging.warning(
            "OSCAR CSV: %d tab(s) outside the %dx%d grid were skipped: %s",
            len(dropped),
            ncols,
            nrows,
            list(dropped),
        )
    out = count.reset_index()
    out["tile_id"] = tile_id
    out["tray_id"] = ""
    out["tab_id"] = range(len(out))
    out["species"] = species
    out["tab_processed"] = 0
    out["OCTAV_pass"] = (out["coral_count"] >= threshold).astype(int)
    return out[OSCAR_COLUMNS].to_csv(index=False, lineterminator="\n")
