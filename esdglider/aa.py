import datetime
import logging
import math
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import xarray as xr

import esdglider.profiles as prof
from esdglider import utils

_log = logging.getLogger(__name__)


def regions_evr(ds: xr.Dataset, evr_file_prefix: str) -> pd.DataFrame:
    """
    From the science timeseries dataset: 1) calculate dive/climb regions,
    2) format output columns, and 3) write dive and climb regions evr files.
    To get just the regions dataframe, see utils.calc_regions

    Parameters
    ----------
    ds : xarray.Dataset
        Science timeseries dataset
    evr_file_prefix : str
        The file name+path prefix to use for the EVR regions file.
        The output filename will be f"{evr_file_prefix}-...-regions.evr"

    Returns
    -------
    pd.DataFrame
        The regions dataframe, with formatted output columns
    """

    # Process the dataset to create 'regions' dataframe
    _log.debug("Calculating regions")
    regions_df = prof.calc_profile_summary(ds, "depth").assign(
        start_date_str=lambda d: d["start_time"].dt.strftime("%Y%m%d"),
        start_time_str=lambda d: d["start_time"].dt.strftime("%H%M%S0000"),
        end_date_str=lambda d: d["end_time"].dt.strftime("%Y%m%d"),
        end_time_str=lambda d: d["end_time"].dt.strftime("%H%M%S0000"),
    )

    # Set values that are used throughout the EVR files
    start_depth = -1
    end_depth = 1000

    # For each of the dive and climb regions:
    direction_mapping = {1: "Dive", -1: "Climb"}
    for i, r in direction_mapping.items():
        _log.info(f"Processing region {r}")
        # Filter for dives/climbs, and set associated variables
        df = regions_df[regions_df["profile_direction"] == i].reset_index(drop=True)
        region_vec = ["EVRG 7 10.0.298.38422", str(len(df))]

        # Loop through each row and generate the file contents
        for row in df.itertuples():
            idx = row.Index + 1  # type: ignore
            line1 = (
                f"13 4 {idx} 0 3 -1 1 "
                + f"{row.start_date_str} {row.start_time_str} {start_depth} "
                + f"{row.end_date_str} {row.end_time_str} {end_depth}"
            )
            line5 = (
                f"{row.start_date_str} {row.start_time_str} {end_depth} "
                + f"{row.end_date_str} {row.end_time_str} {end_depth} "
                + f"{row.end_date_str} {row.end_time_str} {start_depth} "
                + f"{row.start_date_str} {row.start_time_str} {start_depth} 1"
            )
            # 'Append' this row's contents to the region vector
            region_vec.extend(["", line1, "0", "0", r, line5, f"Region {idx}"])

        # Write the regions EVR file
        with open(f"{evr_file_prefix}-{r.lower()}-regions.evr", "w") as f:
            f.write("\n".join(region_vec) + "\n")

    return regions_df


def ancillary_echoview(ds: xr.Dataset, aa_paths: dict):
    """
    Create ancillary files for Echoview acoustics data processing

    Parameters
    ----------
    ds : xarray.Dataset
        Science timeseries dataset
    paths : dict
        A dictionary of acoustic file/directory paths
        See get_path_acoustics for the expected key/value pairs

    Returns
    -------
    Nothing
    """

    _log.info(
        "Creating echoview ancillary data files for %s", 
        utils.get_deployment_name(ds)
    )

    # Prep - stage all outputs locally and promote only after all files succeed
    path_echoview = Path(aa_paths["echoviewdir"])
    _log.info("Will write echoview ancillary data files to %s", path_echoview)

    ds_dt = ds.time.values.astype("datetime64[s]").astype(datetime.datetime)
    mdy_str = [i.strftime("%m/%d/%Y") for i in ds_dt]
    hms_str = [i.strftime("%H:%M:%S") for i in ds_dt]

    with tempfile.TemporaryDirectory(prefix="esdglider-echoview-") as stage_dir:
        stage_path = Path(stage_dir)

        # Regions
        _log.info("Processing regions files")
        staged_evr_prefix = str(stage_path / Path(aa_paths["evrpathprefix"]).name)
        regions_df = regions_evr(ds, staged_evr_prefix)
        staged_regions_csv = stage_path / Path(aa_paths["regionspath"]).name
        _log.info("Writing regions CSV to %s", aa_paths["regionspath"])
        regions_df.to_csv(staged_regions_csv, index=False)

        _log.info("Other echoview ancillary data files")
        # Pitch
        _log.debug("pitch")
        pitch_df = pd.DataFrame(
            {
                "Pitch_date": mdy_str,
                "Pitch_time": hms_str,
                "Pitch_angle": [math.degrees(x) for x in ds["pitch"].values],
            },
        )
        pitch_df.to_csv(stage_path / Path(aa_paths["pitchpath"]).name, index=False)

        # Roll
        _log.debug("roll")
        roll_df = pd.DataFrame(
            {
                "Roll_date": mdy_str,
                "Roll_time": hms_str,
                "Roll_angle": [math.degrees(x) for x in ds["roll"].values],
            },
        )
        roll_df.to_csv(stage_path / Path(aa_paths["rollpath"]).name, index=False)

        # GPS
        _log.debug("gps")
        gps_df = pd.DataFrame(
            {
                "GPS_date": [i.strftime("%Y-%m-%d") for i in ds_dt],
                "GPS_time": hms_str,
                "Latitude": ds["latitude"].values,
                "Longitude": ds["longitude"].values,
            },
        )
        gps_df.to_csv(stage_path / Path(aa_paths["gpspath"]).name, index=False)

        # Depth
        _log.debug("depth")
        depth_df = pd.DataFrame(
            {
                "Depth_date": [i.strftime("%Y%m%d") for i in ds_dt],
                "Depth_time": [f"{i.strftime('%H%M%S')}0000" for i in ds_dt],
                "Depth": ds["depth"].values,
                "repthree": 3,
            },
        )
        staged_depth = str(stage_path / Path(aa_paths["depthpath"]).name)
        depth_df.to_csv(staged_depth, index=False, header=False, sep="\t")
        utils.line_prepender(staged_depth, str(len(depth_df.index)))
        utils.line_prepender(staged_depth, "EVBD 3 8.0.73.30735")

        # Promote all staged files only after every file succeeds
        utils.mkdir_pass(aa_paths["ancdir"])
        path_echoview.mkdir(parents=True, exist_ok=True)
        for staged_file in stage_path.iterdir():
            if staged_file.is_file():
                shutil.copy2(staged_file, path_echoview / staged_file.name)

    # Wrap up
    _log.info("Finished writing echoview ancillary data files")
