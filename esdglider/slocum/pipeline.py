"""
Slocum pipeline functions, for ESD-specific processing of slocum glider files
"""

import ast
import logging
import math
import os
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pyglider.ncprocess as pgncprocess
import pyglider.slocum as pgslocum
import pyglider.utils as pgutils
import xarray as xr
import yaml

import esdglider.profiles as prof
from esdglider import defaults, paths, qartod, utils
from esdglider.slocum import core

_log = logging.getLogger(__name__)


"""
Glider values for ESD slocum pipeline
Note that depth bins will be defined by `np.arange(0, DEPTH_MAX, i)`,
where i is in element of BIN_SIZES

BIN_SIZES: list (integer)
    a list of the (integer) gridded depth bin sizes 
DEPTH_MAX: float
    The maximum value to use when making depth bins
MAXGAP_SECONDS: float
    The maximum allowed gap (in seconds) for ESD processing.
"""

BIN_SIZES = [1, 5]
DEPTH_MAX = 1200.1
MAXGAP_SECONDS = 60


def generate_timeseries(
    deployment_name: str, 
    mode: str, 
    glider_paths: dict,
    *,
    write_raw: bool = True,
    write_eng: bool = True,
    write_sci: bool = True,
    sci_use_m_depth: bool = False,
    run_checks: bool = True,
    run_qc: bool = False,
    file_info: str | None = None,
    binary_search: str | None = None,
    maxgap: int = MAXGAP_SECONDS,
    prof_args: dict | None = None,
) -> dict:
    """
    Generate timeseries netCDF files for the slocum glider deployment.

    Parameters
    ----------
    deployment_name : str
        The name of the glider deployment.
    mode : str
        The mode of operation, either 'rt' (real-time) or 'delayed'.
    glider_paths : dict
        A dictionary containing paths relevant to the glider deployment.
    write_raw : bool, optional
        Whether to write raw timeseries files, by default True.
    write_eng : bool, optional
        Whether to write engineering timeseries files, by default True.
    write_sci : bool, optional
        Whether to write science timeseries files, by default True.
    sci_use_m_depth : bool, optional
        Whether the science timeseries should use the glider measured depth 
        (i.e., "m_depth") as its depth value (True), 
        or use the CTD-calculated depth (i.e., "depth_ctd", calculated from "pressure";
        False, default). 
        In practice, this also specifies whether to use pyglider's 
        binary_to_timeseries to generate the science timeseries (False), 
        or interpolate the science timeseries from the raw timeseries (True)
        Note that this variable does not affect 
        which depth variable is used to calculate profiles. 
        For slocums in esdglider, this is always "m_depth"
    run_checks : bool, optional
        Whether to run checks on the science timeseries, by default True.
        Only relevant if write_sci is True.
    run_qc : bool, optional
        Whether to run qartod tests on science timeseries, by default False.
        Only relevant if write_sci is True.
    file_info : str | None, optional
        Information about the processing file, by default None.
        Will be included in the history attribute of the output netCDF files.
    binary_search : str | None, optional
        The search pattern for binary files.
        If None (default), will default to all uncompressed binary files
    maxgap : int, optional
        The maximum allowed gap (in seconds) for interpolation. 
        By default, will use the module's MAXGAP_SECONDS value.
    prof_args : dict | None, optional
        named optional arguments, passed to esdglider.profiles.findProfiles

    Returns
    -------
    dict
        A dictionary containing the paths to the timeseries files.
    """

    deploymentyaml = glider_paths["deploymentyaml"]
    rawdir = glider_paths["rawdir"]
    tsdir = glider_paths["tsdir"]
    ancdir = glider_paths["ancillarydir"]

    deployment = pgutils._get_deployment(deploymentyaml)
    start_date = deployment["metadata"].get("start_date", None)
    if start_date is None:
        _log.warning(
            "start_date is not specified in deployment metadata. "
            "All valid timestamps will be kept"
        )
    elif isinstance(start_date, datetime):
        _log.debug("start_date read as datetime object - convert back to str")
        start_date = (start_date.replace(tzinfo=None).isoformat() + "Z")
    else:
        if utils.parse_iso8601(start_date) is None:
            _log.error(
                "start_date (%s) is not in a valid ISO 8601 format in "
                "deployment metadata",
                start_date
            )
            raise ValueError(
                "start_date is provided, but is not in a "
                "valid ISO 8601 format in deployment metadata"
            )

    # Check mode, set binary_search regex. Use uncompressed by default
    if mode == "delayed":
        if binary_search is None:
            binary_search = "*.[DEde][Bb][Dd]"
    elif mode == "rt":
        if binary_search is None:
            binary_search = "*.[STst][Bb][Dd]"
    else:
        _log.error("mode must be either 'rt' or 'delayed'")
        raise ValueError("mode must be either 'rt' or 'delayed'")

    if prof_args is None:
        prof_args = {}

    # if use_m_depth:
    prof_depth_var = "m_depth"
    other_depth_var = "depth_ctd"
    # else:
    #     prof_depth_var = "depth_ctd"
    #     other_depth_var = "depth_measured"

    if write_sci and sci_use_m_depth: 
        deployment = pgutils._get_deployment(deploymentyaml)
        if not "m_depth" in deployment['netcdf_variables']:
            _log.error(
                "If using sci_use_m_depth, m_depth variable "
                "must be in deployment netcdf_variables"
            )
            raise ValueError(
                "m_depth variable is required in deployment "
                "netcdf_variables for sci_use_m_depth"
            )

    # If writing any, remove plots
    if write_raw or write_eng or write_sci:
        # Check which dbdreader backend is being used
        utils.check_dbdreader_c_extension()

        # If writing any new files, remove plots
        utils.rmtree(glider_paths["plotdir"])

    # --------------------------------------------
    # Raw
    outname_tsraw  = glider_paths["tsrawpath"]
    outname_tseng  = glider_paths["tsengpath"]
    outname_tssci  = glider_paths["tsscipath"]
    # outname_gr1m   = glider_paths["gr1path"]
    # outname_gr5m   = glider_paths["gr5path"]
    prof_summ_path = glider_paths["profsummpath"]

    if write_raw:
        # Remove relevant files
        _clear_raw_ts(glider_paths, mode)

        # Make directories, if necessary
        utils.makedirs_pass(rawdir)
        utils.makedirs_pass(ancdir)

        _log.info("Generating raw nc")
        raw_yaml_list = [
            deploymentyaml, 
            paths.get_path_yaml_slocum_vars("raw")
        ]

        outname_tsraw = core.binary_to_raw_timeseries(
            glider_paths["binarydir"],
            glider_paths["cacdir"],
            rawdir,
            raw_yaml_list, 
            search=binary_search,
            include_source=True,
            fnamesuffix=f"-{mode}-raw",
            prof_depth_var=prof_depth_var,
            prof_args=prof_args,
        )

        _log.info("Post-processing raw timeseries: %s", outname_tsraw)
        tsraw = xr.load_dataset(outname_tsraw)

        # Attributes
        processing_level_l0 = (
            "Raw Slocum glider time-series dataset from the native "
            "data file format. "
            "Level 0 (L0) processed data timeseries; no corrections, "
            "data screening, or quality control provided."
        )
        tsraw = postproc_attrs(
            tsraw, 
            mode, 
            file_info=file_info,
            start_date=start_date, 
            processing_level=processing_level_l0,
        )

        tsraw.to_netcdf(
            outname_tsraw, 
            mode="w", 
            encoding={'time': core.TIME_ENCODING}, 
        )

        # Save profile summary, get profile index attributes
        _log.info("Writing profile summary CSV to %s", prof_summ_path)
        prof_summ = prof.calc_profile_summary(tsraw, prof_depth_var)
        prof_summ.to_csv(prof_summ_path, index=False)
        num_dives = np.count_nonzero(prof_summ.profile_direction.values == 1)
        _log.info("Deployment %s performed %s dives", deployment_name, num_dives)

        prof_index_attrs = tsraw["profile_index"].attrs

        # Profile and depth sanity checks
        _log.info("raw timeseries checks")
        _log.info("Running profile checks on profile depth var, '%s'", prof_depth_var)
        prof.check_profiles(prof_summ)

        _log.info("Running profile checks on other depth var, '%s'", other_depth_var)
        prof_summ2 = prof.calc_profile_summary(tsraw, other_depth_var)
        prof.check_profiles(prof_summ2)

        utils.check_depth(tsraw["m_depth"], tsraw["depth_ctd"])

    else:
        _log.info("Not writing raw nc. Looking for pre-existing files")
        # Get profile summary
        prof_summ_path = glider_paths["profsummpath"]
        try: 
            prof_summ = pd.read_csv(
                glider_paths["profsummpath"],
                parse_dates=["start_time", "end_time"],
            )
        except FileNotFoundError:
            _log.error("Profile summary CSV file not found: %s", prof_summ_path)
            raise FileNotFoundError(f"File not found: {prof_summ_path}")

        # Get profile index attributes
        try:
            with xr.open_dataset(outname_tsraw) as tsraw:
                _log.debug("Opened existing raw nc file: %s", outname_tsraw)
                prof_index_attrs = tsraw["profile_index"].attrs
        except FileNotFoundError:
            _log.error("The raw nc file not found: %s", outname_tsraw)
            raise FileNotFoundError(f"File not found: {outname_tsraw}")

    prof_index_attrs = tsraw["profile_index"].attrs
    prof_index_attrs["sources"] += ", from raw dataset"


    # --------------------------------------------
    # Eng Timeseries

    if write_eng:
        # Remove relevant files
        _clear_eng_ts(glider_paths)

        # Make directories, if necessary
        utils.makedirs_pass(tsdir)

        # Engineering - uses m_depth as time base
        _log.info("Generating engineering timeseries")
        outname_tseng = pgslocum.binary_to_timeseries(
            glider_paths["binarydir"],
            glider_paths["cacdir"],
            tsdir,
            [deploymentyaml, paths.get_path_yaml_slocum_vars("eng")],
            search=binary_search,
            fnamesuffix=f"-{mode}-eng",
            time_base="m_depth",
            profile_filt_time=None,  # type: ignore
            maxgap=maxgap,
        )

        _log.info(f"Post-processing engineering timeseries: {outname_tseng}")
        tseng = xr.load_dataset(outname_tseng)
        tseng = postproc_tsl1_eng(
            tseng, 
            mode, 
            maxgap, 
            file_info=file_info,
            start_date=start_date, 
            prof_summ=prof_summ,
            prof_index_attrs=prof_index_attrs,
        )
        pgutils._save_dataset(
            tseng,
            outname_tseng, 
            deployment, 
            mode='w',
            encoding={'time': core.TIME_ENCODING},
        )
        del tseng

    # --------------------------------------------
    # Sci Timeseries
    if write_sci:
        # Remove relevant files
        _clear_sci_ts(glider_paths, mode)

        # Make directories, if necessary
        utils.makedirs_pass(tsdir)

        if sci_use_m_depth: 
            _log.info("Generating science timeseries, via raw_to_sci_timeseries")
            with tempfile.TemporaryDirectory() as temp_dir:
                _log.info("Creating temporary raw timeseries in %s", temp_dir)
                outname_temp = core.binary_to_raw_timeseries(
                    glider_paths["binarydir"],
                    glider_paths["cacdir"],
                    temp_dir,
                    deploymentyaml, 
                    search=binary_search,
                    fnamesuffix="-temp",
                    pressure_var="pressure", 
                    prof_depth_var=None,
                )

                _log.info("Processing raw timeseries to science timeseries")
                outname_tssci = core.raw_to_sci_timeseries(
                    outname_temp,
                    tsdir,
                    deploymentyaml,
                    fnamesuffix=f"-{mode}-sci",
                    maxgap=maxgap,
                )
            drop_vars = None

        else:            
            time_base_var = "sci_water_pressure"
            _log.info(
                "Generating science timeseries, "
                + "via pyglider with %s as time_base sensor", 
                time_base_var
            )
            outname_tssci = pgslocum.binary_to_timeseries(
                glider_paths["binarydir"],
                glider_paths["cacdir"],
                tsdir,
                deploymentyaml,
                search=binary_search,
                fnamesuffix=f"-{mode}-sci",
                time_base=time_base_var,
                profile_filt_time=None,  # type: ignore
                maxgap=maxgap,
            )

            # Drop rows in science where pressure is nan, because:
            #   1) in principle there should be no depth if pressure is nan
            #   2) pyglider does a 'zero screen'
            #   3) nan pressure values all appear to be at the surface,
            #       and often have weird associated values
            drop_vars = ["pressure"]

        _log.info("Post-processing science timeseries: %s", outname_tssci)
        tssci = xr.load_dataset(outname_tssci)
        tssci = postproc_tsl1_sci(
            tssci, 
            mode, 
            maxgap, 
            sci_use_m_depth=sci_use_m_depth,
            file_info=file_info,
            start_date=start_date, 
            drop_vars=drop_vars, 
            prof_summ=prof_summ,
            prof_index_attrs=prof_index_attrs,
        )
        pgutils._save_dataset(
            tssci,
            outname_tssci, 
            deployment, 
            mode='w',
            encoding={'time': core.TIME_ENCODING},
        )        
        del tssci

        if run_qc:
            _log.debug("Creating qc variables for science netCDF files")
            qartod.run_qartod_qc(
                input_file=outname_tssci,
                output_file=outname_tssci,
                overwrite_qc=True
            )
            _log.info("Completed QARTOD QC workflow for science timeseries")


    # --------------------------------------------
    # Checks
    if write_eng or write_sci:
        _log.info("final eng/sci timeseries checks")
        tseng = xr.load_dataset(outname_tseng)
        tssci = xr.load_dataset(outname_tssci)

        # Brief profile sanity check - check_profiles done in postproc-general
        prof_max_diff = abs(
            (tssci.profile_index.max() - tseng.profile_index.max()).values,
        )
        if prof_max_diff > 0.5:
            _log.warning(
                "The max profile idx of eng and sci timeseries is different "
                + "by more than 0.5. This means they may have "
                + "a different number of functional profiles",
            )
            _log.warning(
                "Min idx for eng / sci: %d / %d", 
                tseng.profile_index.values.min(), tssci.profile_index.values.min()
            )
            _log.warning(
                "Max idx for eng / sci: %d / %d", 
                tseng.profile_index.values.max(), tssci.profile_index.values.max()
            )
        else:
            _log.info("The eng and sci timeseries have the same functional profiles")

    else:
        _log.info("Not writing timeseries nc")

    if run_checks:
        _log.info("Checking cdom status, and flbbcd autoexec and PAR values")

        with xr.open_dataset(outname_tsraw) as tsraw:
            check_flbbcd_autoexec(tsraw)

        with xr.open_dataset(outname_tssci) as tssci:
            utils.check_cdom_date(tssci)
            utils.check_par(tssci)
            
        _log.info("Done checks")

    # --------------------------------------------
    return {
        "outname_tsraw": outname_tsraw,
        "outname_tseng": outname_tseng,
        "outname_tssci": outname_tssci,
    }


def _clear_raw_ts(glider_paths: dict, mode: str):
    """
    Remove (purge) relevant files if rewriting the raw timeseries
    Returns nothing
    """
    utils.rmtree(glider_paths["ngdacdir"])
    utils.rmtree(glider_paths["plotdir"])

    for dir_key in ["rawdir", "ancillarydir"]:
        dir = Path(glider_paths[dir_key])
        regex = f"*-{mode}-*"
        _log.debug("Removing files with regex %s from directory: %s", regex, dir)

        matching_files = [str(f) for f in dir.glob(regex) if f.is_file()]
        for f in matching_files:
            utils.remove_file(f)


def _clear_eng_ts(glider_paths: dict):
    """
    Remove (purge) relevant files if rewriting the engineering timeseries
    Returns nothing
    """
    utils.rmtree(glider_paths["plotdir"])
    utils.remove_file(glider_paths["tsengpath"])


def _clear_sci_ts(glider_paths: dict, mode: str):
    """
    Remove (purge) relevant files if rewriting the science timeseries
    Returns nothing
    """
    utils.rmtree(glider_paths["ngdacdir"])
    utils.rmtree(glider_paths["plotdir"])

    utils.remove_file(glider_paths["tsscipath"])

    for dir_key in ["griddir"]:
        dir = Path(glider_paths[dir_key])
        regex = f"*-{mode}-*"
        _log.debug("Removing files with regex %s from directory: %s", regex, dir)

        matching_files = [str(f) for f in dir.glob(regex) if f.is_file()]
        for f in matching_files:
            utils.remove_file(f)

    # Clear imagery timeseries and echoview files, if they exist
    imgcsv = paths.get_helper_path_imgcsv(
        glider_paths["deployment_name"], 
        glider_paths["ancillarydir"]
    )
    utils.remove_file(imgcsv)
    
    echoview_path = paths.get_helper_path_echoview(glider_paths["ancillarydir"])
    utils.rmtree(echoview_path)


def postproc_attrs(
        ds: xr.Dataset, 
        mode: str, 
        *, 
        file_info: str | None = None,
        start_date: str |None = None, 
        processing_level: str | None = None,
    ) -> xr.Dataset:
    """
    Update attributes of xarray Dataset ds, including:
        - running pyglider's utils.fill_metadata
        - determining glider ID. The datetime is extracted from either 
          'start_date' attribute if it exists, 
          or the first glider timestamp
        - setting 'title' as equivalent to 'id'
        - setting other ESD-specific attributes (e.g., license, file, history)

    Used for all of eng, sci, and raw timeseries

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset to update attributes for.
    mode : str
        Deployment mode, either 'rt' or 'delayed'
    file_info : str | None, optional
        Information about the processing file, by default None.
    start_date : str | None, optional
        The start date of the deployment in ISO 8601 format, by default None.
    processing_level : str | None, optional
        A string to be written to the 'processing_level' attribute of the 
        dataset. 
        If None, then attribute is not written or modified.

    Returns
    -------
    xr.Dataset
        ds, with updated attributes
    """

    # Rerun pyglider metadata functions, now that drop_bogus has been run,
    # for the sake of times. 
    # Metadata and device info have already been added, so not needed here
    ds = pgutils.fill_metadata(ds, {}, {})
    ds.attrs['Metadata_Conventions'] = (
        "Unidata Dataset Discovery v1.0, COARDS, CF-1.8"
    )
    # ds.attrs['Conventions'] = 'CF-1.8'
    # ds.attrs['standard_name_vocabulary'] = 'CF Standard Name Table v72'

    # Drop some attributes from pyglider we don't want to keep
    attrs_to_drop = [
        "deployment_start", 
        "deployment_end", 
    ]
    for attr in attrs_to_drop:
        ds.attrs.pop(attr, None)

    # ID
    # Check glider ID with start_date vs ID from time0, as applicable
    # Use "%Y%m%dT%H%M" because this is desired IOOS format
    time0_str = ds.time.values[0].astype("datetime64[s]").item().strftime("%Y%m%dT%H%M")
    if start_date is None:
        attrs_to_drop.append("start_date")
        min_dt_str = time0_str

    else:
        ds.attrs["start_date"] = start_date
        min_dt64 = utils.parse_iso8601(start_date)
        min_dt_str = min_dt64.strftime("%Y%m%dT%H%M")  # type: ignore
        if min_dt_str != time0_str:
            _log.warning(
                "The time component of the dataset ID "
                "generated from the metadata (%s) is demostrably "
                "different from that generated from the time (%s). "
                "Using the ID from the metadata",
                min_dt_str,
                time0_str,
            )

    ds.attrs["id"] = f"{ds.attrs['glider_name']}-{min_dt_str}"

    # Other ESD-specific updates
    ds.attrs["title"] = ds.attrs["id"]

    attrs_z = [
        "date_created", 
        "date_issued", 
        "time_coverage_end", 
        "time_coverage_start", 
        "start_date", 
    ]
    for attr in attrs_z:
        _log.debug("Checking attribute %s for Z suffix", attr)
        if ds.attrs[attr].endswith("Z"):
            _log.debug("The attribute string ends with Z")
        else:
            _log.debug("The attribute string does not end with Z")
            dt = utils.parse_iso8601(ds.attrs[attr])
            if dt:
                ds.attrs[attr] = (dt.isoformat() + "Z")
            else:
                _log.error(
                    "The attribute %s (%s) is not in a valid ISO 8601 format",
                    attr,
                    ds.attrs[attr], 
                )
    
    if file_info is None:
        file_info = "netCDF files created using"
    ds.attrs["history"] = f"{utils.datetime_now_utc()}: {file_info}: " + "; ".join(
        [
            f"deployment_name={utils.get_deployment_name(ds)}",
            f"mode={mode}",
            f"esdglider v{metadata.version('esdglider')}",
            f"pyglider v{metadata.version('pyglider')}",
            f"dbdreader v{metadata.version('dbdreader')}",
        ],
    )

    if processing_level is not None:
        ds.attrs["processing_level"] = processing_level

    ds = utils.sort_attrs(ds)

    return ds


def postproc_tsl1(
    ds: xr.Dataset,
    mode: str,
    maxgap: int, 
    *, 
    file_info: str | None = None,
    start_date: str | None = None,
    drop_vars: list | None = None,
    prof_summ: pd.DataFrame | None = None,
    prof_index_attrs: dict | None = None,
) -> xr.Dataset:
    """
    Post-processing steps shared by both the L1 timeseries (sci and eng):
        - dropping bogus times, meaning times:
            - before 1970-01-01
            - before the deployment start (if specified via attr 'start_date')
            - after the current time
        - dropping bogus values (utils.drop_bogus)
        - dropping data 'rows' where a variable specified in 'drop_vars'
          contains NaN values
        - updating dataset distance_over_ground
        - updating the profile indices from the profile summary CSV file (if 
          prof_summ or prof_index_attrs is None, then profiles will not be joined)
        - running postproc_attrs
        - updating 'processing_level' attribute

    Returns the Dataset ds with updated values and attributes

    Parameters
    ----------    
    ds : xarray.Dataset
        L1 (eng or sci) timeseries dataset
    mode : str
        Deployment mode, either 'rt' or 'delayed'
    maxgap : int
        The maximum allowed gap (in seconds) for interpolation.
    file_info : str | None, optional
        Information about the processing file, by default None.
    start_date : str | None, optional
        Passed to postproc_attrs
    drop_vars : list | None, optional
        List of variables for which to drop the whole timestamp 
        if they contain NaN values, by default None
    prof_summ : pd.DataFrame | None, optional
        Profile summary DataFrame, by default None
    prof_index_attrs : dict | None, optional
        Profile index attributes, by default None

    Returns
    -------
    xarray.Dataset
        post-processed L1 timeseries dataset
    """

    # DROP BOGUS VALUES
    # Remove times that are nan / <min_dt / >current time, and drop other bogus values
    _log.info("The given timeseries has %s data points", ds.time.shape[0])
    ds = utils.drop_bogus(
        ds, 
        min_dt=start_date or "1970-01-01", #1970-01-01 if None
        max_drop=True
    )

    # Check for and verbosely remove any duplicated timestamps
    ds_index = ds.get_index("time")
    if ds_index.duplicated().any():
        df_dup = ds_index.duplicated()
        _log.warning(
            "There are %d duplicated timestamps in the current dataset. "
            "The second of the duplicated timestamps will be dropped. "
            "Indexes, of the original dataset: %s",
            df_dup.sum(),
            ", ".join([str(i[0]) for i in np.argwhere(df_dup)]),  # type: ignore
        )
        ds = ds.sel(time=~df_dup)

    # Drop nan values for any other specified parameters
    if drop_vars is not None:
        # This functionality is here so it is run after drop_bogus
        for var in drop_vars:
            if var in list(ds.keys()):
                num_orig = len(ds.time)
                var_nan = np.isnan(ds[var].values)
                _log.info(
                    "Dropping %d points with nan values for %s", 
                    var_nan.sum(), 
                    var
                )
                _log.debug(f"depth values: {ds.depth.values[var_nan]}")
                if any(ds.depth.values[var_nan] >= 5):
                    _log.warning(
                        "Some nan %s values that will be "
                        "dropped have a depth >=5",
                        var
                    )
                ds = ds.where(~np.isnan(ds[var]), drop=True)
                num_dropped_values = num_orig - len(ds.time)
                if num_dropped_values > 0:
                    _log.info("Dropped %d nan %s values", num_dropped_values, var)

    # VALUES: RECALCULATE
    # After dropping bogus timestamps, recalculate distance over ground
    ds = pgutils.get_distance_over_ground(ds)

    # PROFILES
    # Update the profile indices from the profile summary CSV file
    if prof_summ is not None and prof_index_attrs is not None:
        _log.info("Join profiles, from raw timeseries, by time windows")
        # prof_index_attrs["sources"] += ", from raw dataset"
        ds = prof.join_profiles(ds, prof_summ, prof_index_attrs)        
    else:
        _log.debug("Profile info not provided - skipping profiles")

    # ATTRIBUTES
    processing_level_l1 = (
        "Level 1 (L1) processed data timeseries. "
        "Values have been interpolated via linear fill, "
        f"with a 'maxgap' of {maxgap} seconds. "
        "Minimal data screening."
    )
    ds = postproc_attrs(
        ds, 
        mode, 
        file_info=file_info, 
        start_date=start_date, 
        processing_level=processing_level_l1,
    )

    return ds


def postproc_tsl1_eng(
    ds: xr.Dataset,
    mode: str, 
    maxgap: int, 
    *, 
    file_info: str | None = None,
    start_date: str | None = None,
    prof_summ: pd.DataFrame | None = None,
    prof_index_attrs: dict | None = None,
) -> xr.Dataset:
    """
    Engineering timeseries-specific post-processing, including:
        - Renames depth_measured to depth
        - Calls postproc_tsl1
        - Updates dataset's comment attribute: adds text "Engineering-only timeseries"

    Parameters
    ----------
    ds : xarray.dataset
        Engineering timeseries dataset
    mode : str
        Deployment mode, either 'rt' or 'delayed'
    maxgap : int
        The maximum allowed gap (in seconds) for interpolation.
    file_info : str | None, optional
        Information about the processing file, by default None
    start_date : str | None, optional
        Passed through to postproc_attrs
    prof_summ : pd.DataFrame | None, optional
        Profile summary DataFrame, by default None
    prof_index_attrs : dict | None, optional
        Profile index attributes, by default None

    Returns
    -------
    xarray.Dataset
        post-processed engineering timeseries dataset
    """

    _log.debug("begin eng postproc: ds has %d values", len(ds.time))

    # Rename to depth
    try:
        ds = ds.rename({"m_depth": "depth"})
    except ValueError:
        _log.error("m_depth not found in engineering dataset")
        raise ValueError("m_depth not found in engineering dataset")

    # # Get profile_direction from m_depth
    # ds = prof.get_fill_profiles(ds, "time", "m_depth", prof_args)
    # ds = ds.drop_vars("profile_index")

    # General updates
    ds = postproc_tsl1(
        ds=ds, 
        mode=mode, 
        maxgap=maxgap, 
        file_info=file_info,
        start_date=start_date, 
        prof_summ=prof_summ,
        prof_index_attrs=prof_index_attrs,
    )

    # Update eng-specific attributes
    eng_comment = "Engineering-only timeseries"
    ds.attrs["comment"] = utils.append_string(ds.attrs["comment"], eng_comment)

    _log.debug("end eng postproc: ds has %d values", len(ds.time))

    return ds


def postproc_tsl1_sci(
        ds: xr.Dataset, 
        mode: str,
        maxgap: int, 
        sci_use_m_depth: bool,
        *,
        file_info: str | None = None,
        start_date: str | None = None,
        drop_vars: list | None = None,
        prof_summ: pd.DataFrame | None = None,
        prof_index_attrs: dict | None = None,
    ) -> xr.Dataset:
    """
    Science timeseries-specific post-processing, including:
        - if sci_use_m_depth is True, try to rename m_depth to depth
        - calculate variable 'profile_direction' from variable 'depth'
        - run postproc_tsl1
        - ensure that temperature and potential temperature have correct units (degrees_C)

    Parameters
    ----------
    ds : xarray.Dataset
        Science timeseries dataset
    mode : str
        Deployment mode, either 'rt' or 'delayed'
    maxgap : int
        The maximum allowed gap (in seconds) for interpolation.
    file_info : str | None, optional
        Information about the processing file, by default None.
    start_date : str | None, optional
        Passed through to postproc_attrs
    drop_vars : list | None, optional
        List of variables for which to drop the whole timestamp 
        if they contain NaN values, by default None
    sci_use_m_depth : bool, optional
        If True, then tries to rename the variable 'm_depth'
        to 'depth'. Passed directly from generate_timeseries
    prof_summ : pd.DataFrame | None, optional
        Profile summary DataFrame, by default None
    prof_index_attrs : dict | None, optional
        Profile index attributes, by default None

    Returns
    -------
    xarray.Dataset
        post-processed science timeseries dataset
    """

    # ds = xr.load_dataset(ds_file)
    _log.debug("begin sci postproc: ds has %d values", len(ds.time))

    # If using measured depth, rename it to 'depth' for consistency
    try:
        if sci_use_m_depth:
            ds = ds.rename({"m_depth": "depth"})
    except KeyError:
        _log.warning(
            "m_depth not found in dataset, cannot rename to depth. "
            + "This function will likely fail."
        )

    ds = prof.get_fill_profiles(ds, "time", "depth")
    ds = ds.drop_vars("profile_index")

    # Temperature/potential temperature units consistency check
    if 'temperature' in ds.variables and 'potential_temperature' in ds.variables:
        temp_units = ds['temperature'].attrs['units']
        if temp_units != "degrees_C":
            _log.warning(
                "Temperature units are 'degrees_C'. Is this intentional? "
                "Current units: %s",
                temp_units
            )
        else:
            ds['potential_temperature'].attrs['units'] = temp_units

        if temp_units != ds['potential_temperature'].attrs['units']:
            _log.warning(
                "Potential temperature units do not match temperature units. "
                "Current potential temperature units: %s, temperature units: %s",
                ds['potential_temperature'].attrs['units'],
                temp_units
            )

    # General updates
    ds = postproc_tsl1(
        ds=ds,
        mode=mode,
        maxgap=maxgap,
        file_info=file_info,
        start_date=start_date,
        drop_vars=drop_vars,
        prof_summ=prof_summ,
        prof_index_attrs=prof_index_attrs,
    )

    _log.debug("end sci postproc: ds has %s values", len(ds.time))

    return ds


def generate_gridded(
    glider_paths: dict,
    write_gridded: bool = True,
    bin_sizes: list[int] = BIN_SIZES, 
    depth_bin_max: float = DEPTH_MAX,
) -> dict:
    """
    Generate gridded netCDF files for the slocum glider deployment.
    
    Parameters
    ----------
    glider_paths : dict
        A dictionary containing paths relevant to the glider deployment.
    write_gridded : bool, optional
        Whether to write gridded netCDF files, by default True.
    bin_sizes : list[int], optional
        List of bin sizes for gridding, by default BIN_SIZES.
    depth_bin_max : float, optional
        Maximum depth for gridding, by default DEPTH_MAX.
    
    Returns
    -------
    dict
        A dictionary containing the paths to the gridded netCDF files.
    """
    
    if BIN_SIZES != [1, 5]:
        _log.warning(
            "The bin_size variable is not the default [1, 5]. "
            "The output paths may be different than expected."
        )
    
    keys_to_extract = [f"gr{i}path" for i in BIN_SIZES]
    keys_to_return = [f"outname_gr{i}m" for i in BIN_SIZES]
    outname_tssci = glider_paths["tsscipath"]
    outnames = {}

    if write_gridded:
        if not os.path.isfile(outname_tssci):
            _log.error("Could not find %s", outname_tssci)
            raise FileNotFoundError(f"Could not find {outname_tssci}")
        
        utils.rmtree(glider_paths["plotdir"])
        for ke in keys_to_extract:
            utils.remove_file(glider_paths[ke])

        _log.info("Gridding science data using given 'depth' var")
        # outnames = _run_pyglider_gridding(outname_tssci, glider_paths)

        for i in bin_sizes:
            _log.info("Generating %sm gridded data", i)
            outname_gr = pgncprocess.make_gridfiles(
                outname_tssci,
                glider_paths["griddir"],
                glider_paths["deploymentyaml"],
                depth_bins=np.arange(0, depth_bin_max, i),
                fnamesuffix=f"-{glider_paths['mode']}-{i}m",
            )
            outnames = outnames | {f"outname_gr{i}m": outname_gr}
        _log.debug("gridded outnames %s", "; ".join(outnames))

    else:
        _log.info("Not writing gridded nc")
        for kr, ke in zip(keys_to_return, keys_to_extract):
            outnames |= {kr: glider_paths[ke]}
        
    return outnames


def check_flbbcd_autoexec(ds: xr.Dataset):
    """
    Check...

    Parameters
    ----------
    binarydir : str
        Path to the binary directory
    cacdir : str
        Path to the cache file directory
    search : str, optional
        Search pattern for the binary files, by default "*.[Dd|Ee][Bb][Dd]"

    Returns
    -------
    Nothing
    
    """

    _log.info("Checking device FLBBCD calibration values")

    # with open(deploymentyaml) as fin:
    #     deployment = yaml.safe_load(fin)

    flbbcd_cal_names = [
        "u_flbbcd_chlor_cwo", 
        "u_flbbcd_chlor_sf", 
        "u_flbbcd_bb_cwo", 
        "u_flbbcd_bb_sf", 
        "u_flbbcd_cdom_cwo", 
        "u_flbbcd_cdom_sf", 
    ]

    # device_data = deployment['glider_devices']    
    if "instrument_flbbcd" in ds.attrs:
        flbbcd_attrs = ast.literal_eval(ds.attrs["instrument_flbbcd"])
        flbbcd_sn = flbbcd_attrs.get("serial_number", None)
        flbbcd_cal_date = flbbcd_attrs.get("calibration_date", None)
    # if "instrument_flbbcd" in device_data:
    #     flbbcd_sn = device_data["instrument_flbbcd"].get("serial_number", None)
    #     flbbcd_cal_date = device_data["instrument_flbbcd"].get("calibration_date", None)

        # TODO: check that all of  are in ds
        
        # Load in esdglider calibration values
        with open(paths.get_path_flbbcd_calibrations(), "r") as fin:
            flbbcd_cals = yaml.safe_load(fin)
        
            try:
                flbbcd_cal_values = flbbcd_cals[flbbcd_sn][flbbcd_cal_date]
            except KeyError:
                _log.warning(
                    "No calibration values found for FLBBCD with serial number %s and calibration date %s", 
                    flbbcd_sn, flbbcd_cal_date
                )
                return 

    #         # Extract values in binary, from the autoexec, and confirm one value per key
    #         dbd = dbdreader.MultiDBD(pattern=f"{binarydir}/{search}", 
    #                                  cacheDir=cacdir)            
 
    #         sensor_data = dbd.get(*flbbcd_cal_names, return_nans=False)
    #         cal_values = [np.unique(i[1]) for i in sensor_data]
            if not all(key in ds for key in flbbcd_cal_names):
                _log.warning(
                    "Not all required FLBBCD calibration keys are present "
                    + "in the dataset. Ending check"
                )
                return 

            cal_values = [np.unique(ds[i].values) for i in flbbcd_cal_names]
            cal_values = [arr[~np.isnan(arr)] for arr in cal_values]
            if not all(len(item) == 1 for item in cal_values):
                _log.warning("Inconsistent calibration values found in binary files. Ending check")
                return 
            
            cal_values = [i[0] for i in cal_values]
            sensor_cals = dict(zip(flbbcd_cal_names, cal_values))
            sensor_cals["u_flbbcd_bb_sf"] = sensor_cals["u_flbbcd_bb_sf"] * 1e-6

            if flbbcd_cal_values.keys() != sensor_cals.keys():
                _log.warning("Mismatch between calibration keys in YAML and binary files. Ending check")
                return 

            for key in flbbcd_cal_names:
                if key in sensor_cals:
                    if not math.isclose(sensor_cals[key], flbbcd_cal_values[key], abs_tol=1e-6):
                        _log.warning(
                            "Calibration value for %s does not match the expected value. "
                            + "Expected: %s, Found: %s", 
                            key, flbbcd_cal_values[key], sensor_cals[key]
                        )
                    else:
                        _log.info("Calibration value for %s matches the expected value", key)                        
                        _log.debug("cal values, from binary files: %s", sensor_cals[key])
                        _log.debug("cal values, from cal document: %s", flbbcd_cal_values[key])
                else:
                    _log.warning("Calibration value for %s not found in binary files", key)
    
            _log.info("Finished checking FLBBCD calibration values")
    else:
        _log.info("No FLBBCD instrument found in deployment yaml")

    

def correct_flbbcd_raw_sci(
    glider_paths: dict, 
    chlor_cal: tuple | None = None,
    cdom_cal: tuple | None = None,
    bb_cal: tuple | None = None,
    maxgap: float = MAXGAP_SECONDS,
) -> tuple:
    """
    Calculate and save corrected ecopuck (FLBBCD) output values
    
    For the raw dataset, use esdglider's calc_flbbcd function. 

    For the science timeseries, do not calculate the corrected output 
    values from interpolated signal values. 
    Rather, calculate corrected FLBBCD output values using the raw dataset, 
    and then interpolate these values to the science timeseries. 

    Additionally, to mirror the behavior of esdglider/pyglider, 
    the following functions are run on the interpolated science timeseries
    values: pyglider's find_gaps and _zero_screen functions, and
    esdglider's drop_bogus. 

    If the calibration ({var}_cal) inputs are None 
    (this will usually be the case), 
    then the function will attempt to read the calibration values 
    esdglider's data/flbbcd_calibration.yml.

    See `esdglider.utils.calc_flbbcd` for more details. 

    Parameters
    ----------
    glider_paths: dict
        Dictionary containing glider-related paths. 
        Expected keys are "tsrawpath" and "tsscipath".
    chlor_cal: tuple | None
        Calibration values for chlorophyll channel, as (cwo, sf). If None, read from YAML.
    cdom_cal: tuple | None
        Calibration values for CDOM channel, as (cwo, sf). If None, read from YAML.
    bb_cal: tuple | None
        Calibration values for backscatter channel, as (cwo, sf). If None, read from YAML.

    Returns
    -------
    outnames of raw and science dataset as a tuple (outname_tsraw, outname_tssci)
    """

    _log.info("Starting FLBBCD corrections")

    # Read in datasets
    outname_tsraw = glider_paths["tsrawpath"]
    outname_tssci = glider_paths["tsscipath"]
    ds_raw = xr.load_dataset(outname_tsraw)
    ds_sci = xr.load_dataset(outname_tssci)

    # Get calibration values
    if chlor_cal is None or cdom_cal is None or bb_cal is None:
        with open(paths.get_path_flbbcd_calibrations(), "r") as fin:
            flbbcd_cals = yaml.safe_load(fin)

            sn, cdate = utils.get_instrument_sn_date(ds_raw, "instrument_flbbcd")
            try:
                flbbcd_cal_values = flbbcd_cals[sn][cdate]
                if chlor_cal is None:
                    chlor_cal = (flbbcd_cal_values["u_flbbcd_chlor_cwo"], 
                                flbbcd_cal_values["u_flbbcd_chlor_sf"])
                if cdom_cal is None:
                    cdom_cal = (flbbcd_cal_values["u_flbbcd_cdom_cwo"], 
                                flbbcd_cal_values["u_flbbcd_cdom_sf"])
                if bb_cal is None:
                    bb_cal = (flbbcd_cal_values["u_flbbcd_bb_cwo"], 
                            flbbcd_cal_values["u_flbbcd_bb_sf"])
            except KeyError:
                _log.warning(
                    "No calibration values found for FLBBCD with serial number %s and calibration date %s. Exiting", 
                    sn, cdate
                )
                return outname_tsraw, outname_tssci

    # Calculate corrected raw values
    ds_raw_cor = utils.calc_flbbcd(ds_raw, chlor_cal, cdom_cal, bb_cal)

    # Interpolate raw values for science timeseries. Add comments
    ds_sci_cor = ds_sci.copy(deep=True)
    msg = "Interpolated from raw values, after correct calibration values applied."
    t = ds_sci_cor.time.values.astype(np.int64) / 1e9

    # for var in ["chlorophyll", "cdom", "backscatter_700"]:
    for source in ["sci_flbbcd_chlor_units", "sci_flbbcd_cdom_units", "sci_flbbcd_bb_units"]:
        var_raw = utils.get_var_by_source(ds_raw_cor, source)
        var_sci = utils.get_var_by_source(ds_sci_cor, source)
        
        if var_raw in ds_raw_cor.data_vars and var_sci in ds_sci_cor.data_vars:
            # Filter for non-nan raw values
            val_raw_notna = ~np.isnan(ds_raw_cor[var_raw].values)
            _t = ds_raw_cor.time.values.astype(np.int64)[val_raw_notna] / 1e9
            val = ds_raw_cor[var_raw].values[val_raw_notna] 
            
            # Interpolate raw values to sci timestamps, and do screens
            val_interp = np.interp(t, _t, val, left=np.nan, right=np.nan)
            tg_ind = pgutils.find_gaps(_t, t, maxgap)
            val_interp[tg_ind] = np.nan
            val_interp = pgutils._zero_screen(val_interp)

            # Update ds object with values and attributes
            ds_sci_cor[var_sci].values = val_interp
            ds_sci_cor[var_sci].attrs["comment"] = utils.append_string(
                ds_sci_cor[var_sci].attrs["comment"], msg)
        else:
            _log.warning(
                "Source %s not found in both raw and science datasets, "
                + "skipping correction", 
                source
            )

    ds_sci_cor = utils.drop_bogus(ds_sci_cor)

    _log.info("Writing corrected raw and science timeseries to netcdf")
    ds_raw_cor.to_netcdf(outname_tsraw, encoding={'time': core.TIME_ENCODING})
    ds_sci_cor.to_netcdf(outname_tssci, encoding={'time': core.TIME_ENCODING})

    _log.info("Done FLBBCD correction")
    return outname_tsraw, outname_tssci


def correct_cdom_raw_sci(glider_paths: dict):
    """
    Correct or remove CDOM values in the raw and science timeseries datasets, 
    via the check_cdom function.

    Parameters
    ----------
    glider_paths: dict
        Dictionary containing glider-related paths. 
        Expected keys are "tsrawpath" and "tsscipath".

    Returns
    -------
    outnames of raw and science dataset as a tuple (outname_tsraw, outname_tssci)
    """


    # Read in datasets
    outname_tsraw = glider_paths["tsrawpath"]
    outname_tssci = glider_paths["tsscipath"]
    ds_raw = xr.load_dataset(outname_tsraw)
    ds_sci = xr.load_dataset(outname_tssci)

    _log.info("Starting CDOM correction for raw dataset")
    ds_raw_cor = utils.correct_cdom(ds_raw)
    _log.info("Writing corrected raw timeseries to netcdf")
    ds_raw_cor.to_netcdf(outname_tsraw, encoding={'time': core.TIME_ENCODING})

    _log.info("Starting CDOM correction for science dataset")
    ds_sci_cor = utils.correct_cdom(ds_sci)
    _log.info("Writing corrected science timeseries to netcdf")
    ds_sci_cor.to_netcdf(outname_tssci, encoding={'time': core.TIME_ENCODING})

    _log.info("Done CDOM correction")
    return outname_tsraw, outname_tssci


def drop_ts_ranges(
    ds : xr.Dataset,
    drop_list : list[tuple[str, str]],
    dstype : str,
    *, 
    plotdir: str | None = None,    
    # prof_summ: pd.DataFrame | None = None,
    # prof_index_attrs: dict | None = None,
    # outname: str | None = None,
    # profsummdir: str | None = None,
    # # prof_depth_var : dict | None = None,
    # prof_args : dict | None = None,
) -> xr.Dataset:
    """
    Drop dataset points that are within given time ranges,
    and perform relevant post-processing.

    This function is used within processing scripts, if a certain time range
    has been decided to exclude during review

    Post-processing includes:
    1) Plotting the points that were dropped, if plotdir is not None
    2) Rerunning pgutils.get_distance_over_ground
    3a) Writing new profiles and calculating new profile summary,
        if dstype is "raw", or
    3b) Reading in profile summary from profsummdir, and using summary
        to 'join' profile info to ds using utils.join_profiles
    4) Running utils.check_profiles
    5) Writing to netcdf file, if outnname is not None

    Parameters
    ----------
    ds : xarray Dataset
        Timeseries dataset
    drop_list : list of string tuples
        A list of string tuples of time ranges to drop from ds.
        These strings will be processed by np.datetime64()
        If dropping a single time, use this value for both values of the tuple
    dstype : str
        String indicating if ds is a raw, eng, or sci timeseries;
        passed to plots.scatter_drop_plot
    plotdir : str | None (default None)
        Path to plot directory; passed to plots.scatter_drop_plot
        If None, then no plots are saved


    outname : str | None (default None)
        If not None, then ds is written to this path
    profsummdir : str | None (default None)
        Path to profile summary CSV. Ignored if dstype is raw.
        If not None and dstype is eng or sci, will join profiles
    prof_args : dict | None, optional
        named optional arguments, for esdglider.profiles.findProfiles

    Returns
    -------
    xarray Dataset
        Input ds, with points within specified time ranges dropped.
        Also saves 'dropped' scatter plots to plotdir, if specified.
    """
    try:
        from esdglider.plots import scatter_drop_plot
    except ImportError as exc:
        raise ImportError(
            "Plotting dependencies are missing. "
            "Install them with `pip install 'esdglider[plots]'`."
        ) from exc

    _log.info(
        "There are %d points in the original %s dataset",
        len(ds.time),
        dstype,
    )

    # Create the mask framework
    todrop = np.full(len(ds.time), False)

    # For each tuple in drop_list, update todrop array
    for i in drop_list:
        i_todrop = (ds.time.values >= np.datetime64(i[0])) & (
            ds.time.values <= np.datetime64(i[1])
        )
        todrop = todrop | i_todrop
        num_todrop = np.count_nonzero(i_todrop)
        _log.info(f"Dropping {num_todrop} points between {i[0]} and {i[1]}")

    # Make plot
    if plotdir is not None:
        scatter_drop_plot(ds, todrop, dstype, plotdir)

    # Drop time(s)
    todrop_mask = xr.DataArray(todrop, dims="time", coords={"time": ds.time})
    ds = ds.where(~todrop_mask, drop=True)
    _log.info(f"There are now {len(ds.time)} points in the dataset")

    # Distance over ground, if relevant
    if "distance_over_ground" in ds:
        _log.info("Calculating new distance over ground")
        ds = pgutils.get_distance_over_ground(ds)

    # # Profiles
    # if prof_summ is not None and prof_index_attrs is not None:
    #     _log.info("Join profiles, from raw timeseries, by time windows")
    #     prof_index_attrs["sources"] += ", from raw dataset"
    #     ds = prof.join_profiles(ds, prof_summ, prof_index_attrs)

    # if dstype == "raw" and profsummdir is not None:
    #     _log.info("Calculating new profiles for raw dataset")
    #     tsraw = prof.get_fill_profiles(ds, "time", "depth_measured", prof_args)
    #     prof_summ = prof.calc_profile_summary(tsraw, "depth_measured")
    #     prof_summ.to_csv(profsummdir, index=False)
    #     prof.check_profiles(prof_summ)
    # elif profsummdir is not None:
    #     _log.info("Join-calculating new profiles for eng/sci dataset")
    #     prof_summ_raw = pd.read_csv(profsummdir, parse_dates=["start_time", "end_time"])
    #     prof.join_profiles(ds, prof_summ_raw, prof_args)
    #     prof.check_profiles(prof.calc_profile_summary(ds, "depth"))
    # else:
    #     _log.info("No profile work")

    # # Write to netcdf
    # if outname is not None:
    #     _log.info(f"Writing dataset to {outname}")
    #     ds.to_netcdf(
    #         outname,
    #         mode='w',
    #         encoding={'time': core.time_encoding},
    #     )

    return ds


def complete_profile_correction(
        tsraw: xr.Dataset, 
        tseng: xr.Dataset | None, 
        tssci: xr.Dataset | None, 
        glider_paths: dict, 
        # use_m_depth: bool = False,
        # prof_depth_var: str | None = None,
        # prof_index_attrs: dict,   
        # prof_args: dict | None = None
    ):
    """
    Sometimes, the profile indices need to be adjusted by hand. For instance:
    `tsraw["profile_index"].loc[{"time": "2024-11-13 15:14:59"}] = 590.5`

    Typically, this is done for the raw dataset, 
    the profile summary CSV is written, 
    and the new profiles are applied to the eng and sci datasets.
    This function performs these steps, and writes the profile summary CSV 
    and eng/sci datasets to disk.

    The profile index attributes are extracted from the raw timeseries, 
    including the depth variable used for the profiles. 
    These attributes are added the the eng/sci datasets, with the phrase 
    ", from raw dataset" added to the end of the 'sources' attribute.

    If either tseng or tssci do not need to be updated, 
    they can be passed as `None` and will be ignored.


    Parameters
    ----------
    tsraw : xarray.Dataset
        Raw timeseries dataset
    tseng : xarray.Dataset | None
        Engineering timeseries dataset (or None if not available)
    tssci : xarray.Dataset | None
        Science timeseries dataset (or None if not available)
    glider_paths : dict
        Dictionary containing glider-related paths.

    Returns
    -------
    None
    """

    _log.info(
        "Completing profile correction by writing new profile summary, "
        + "applying profiles to eng/sci datasets (as applicable), "
        + "and saving three timeseries datasets (as applicable)"
    )

    # Extract info from raw dataset attributes
    prof_index_attrs = tsraw["profile_index"].attrs

    source_split = prof_index_attrs["sources"].split()
    prof_depth_var = next((i for i in source_split if 'depth' in i), None)
    if prof_depth_var is None:
        _log.error("No depth variable found in profile index sources")
        raise ValueError("No depth variable found in profile index sources")
        
    prof_index_attrs["sources"] += ", from raw dataset"

    # Finish profiles
    prof_summ = prof.calc_profile_summary(tsraw, prof_depth_var)
    prof_summ.to_csv(glider_paths["profsummpath"], index=False)
    prof.check_profiles(prof_summ)
    _log.info("Wrote new profile summary to %s", glider_paths["profsummpath"])

    # Save raw dataset
    tsraw.to_netcdf(
        glider_paths["tsrawpath"], 
        encoding={'time': core.TIME_ENCODING}
    )
    _log.info("Wrote raw timeseries to %s", glider_paths["tsrawpath"])

    # Apply new profiles to sci and eng, and save
    if tseng is not None:
        tseng = prof.join_profiles(tseng, prof_summ, prof_index_attrs)
        tseng.to_netcdf(
            glider_paths["tsengpath"], 
            encoding={'time': core.TIME_ENCODING}
        )
        _log.info("Wrote eng timeseries with new profiles to %s", glider_paths["tsengpath"])

    if tssci is not None:
        tssci = prof.join_profiles(tssci, prof_summ, prof_index_attrs)
        tssci.to_netcdf(
            glider_paths["tsscipath"], 
            encoding={'time': core.TIME_ENCODING}
        )
        _log.info("Wrote science timeseries with new profiles to %s", glider_paths["tsscipath"])


def update_ngdac_profile_attributes(
    ds: xr.Dataset,
    deployment: dict,
    trajectory: str,
) -> xr.Dataset:
    """
    Apply ESD-specific metadata updates to a pyglider NGDAC profile.

    Updates the trajectory, platform, and instrument metadata and removes
    instrument metadata stored as global attributes. Returns the updated
    xarray Dataset without modifying the source NetCDF file in place.

    Parameters
    ----------
    ds : xarray.Dataset
        Profile dataset created by pyglider.
    deployment : dict
        Deployment configuration loaded from the deployment YAML.
    trajectory : str
        Deployment trajectory ID from the science timeseries NetCDF.

    Returns
    -------
    xarray.Dataset
        Updated profile dataset containing ESD-specific metadata.
    """

    # LOAD DEPLOYMENT METADATA
    meta = deployment["metadata"]
    instrument_meta = deployment["glider_devices"]

    # DROP GEOSPATIAL_ AND TIME_COVERAGE_ ATTRIBUTES
    for attr_name in list(ds.attrs):
        if attr_name.startswith("geospatial_"):
            del ds.attrs[attr_name]
        if attr_name.startswith("time_coverage_"):
            del ds.attrs[attr_name]

    # TRAJECTORY
    # ESD USES THE DEPLOYMENT ID FROM THE SCIENCE TIMESERIES
    ds["trajectory"] = trajectory.encode()
    ds["trajectory"].attrs.update(
        {
            "cf_role": "trajectory_id",
            "comment": (
                "A trajectory is a single deployment of a glider "
                "and may span multiple data files."
            ),
            "long_name": "Trajectory/Deployment Name",
        }
    )

    # Instruct xarray to write as 1D char array using 'traj_strlen'
    ds["trajectory"].encoding["dtype"] = "S1"
    ds["trajectory"].encoding["char_dim_name"] = "traj_strlen"

    # PLATFORM
    ds["platform"].attrs["id"] = meta["glider_name"]

    # LIST ALL INSTRUMENTS DEFINED IN glider_devices
    instrument_str = ", ".join(
        instrument_meta.keys()
    )

    ds["platform"].attrs["instrument"] = instrument_str
    ds["platform"].attrs["long_name"] = (
        f"{meta['glider_model']} "
        f"{meta['glider_name']}"
    )
   

    # REMOVE INSTRUMENT GLOBAL ATTRIBUTES
    # Instrument metadata are stored on instrument variables instead.
    for attr_name in list(ds.attrs):
        if attr_name.startswith("instrument_"):
            del ds.attrs[attr_name]

    # INSTRUMENTS
    for name, attrs in instrument_meta.items():

        # pyglider ALREADY CREATES instrument_ctd
        # CREATE ADDITIONAL ESD INSTRUMENT VARIABLES
        if name not in ds.variables:
            ds[name] = xr.DataArray(
                np.int32(1)
            )

        # APPLY INSTRUMENT METADATA FROM glider_devices
        for attr_name, attr_value in attrs.items():

            # _FillValue IS HANDLED THROUGH NETCDF ENCODING
            if attr_name == "_FillValue":
                continue

            ds[name].attrs[attr_name] = attr_value

    return ds


def create_ngdac_profiles(
    inname: str | Path,
    outdir: str | Path,
    deploymentyaml: str | Path,
    force: bool = False,
):
    """
    Create NGDAC profile NetCDF files from a science timeseries NetCDF.

    Individual profiles are created using pyglider's
    ``extract_timeseries_profiles`` function in a temporary directory.
    Each profile is updated with ESD-specific NGDAC metadata and written
    as a new NetCDF file using the glider name and profile timestamp.
    The input science NetCDF is expected to have already undergone QARTOD
    quality control.

    Parameters
    ----------
    inname : str or Path
        Science timeseries NetCDF file to break into profiles.
    outdir : str or Path
        Directory where final profile NetCDF files are written.
    deploymentyaml : str or Path
        Deployment YAML file used to create the timeseries NetCDF.
    force : bool, default False
        Force overwriting existing profile NetCDF files.

    Returns
    -------
    None
    """

    # READ DEPLOYMENT CONFIGURATION
    with open(deploymentyaml) as fin:
        deployment = yaml.safe_load(fin)

    # GET GLIDER NAME FOR PROFILE FILENAMES
    glider_name = deployment["metadata"]["glider_name"]

    # GET DEPLOYMENT TRAJECTORY ID FROM SCIENCE NETCDF
    with xr.open_dataset(inname) as ds:
        trajectory = ds.attrs["id"]

    # CREATE OUTPUT DIRECTORY
    outdir = Path(outdir)
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # CREATE A TEMPORARY DIRECTORY FOR pyglider OUTPUT
    with tempfile.TemporaryDirectory() as temp_dir:

        # CREATE INDIVIDUAL PROFILE NETCDF FILES USING pyglider
        pgncprocess.extract_timeseries_profiles(
            str(inname),
            temp_dir,
            [str(deploymentyaml)],
            force=True,
        )

        # FIND THE PROFILE FILES CREATED BY pyglider
        profile_files = sorted(
            Path(temp_dir).glob("*.nc")
        )

        # PROCESS EACH PROFILE
        _log.info("Processing %d profile files generated by pyglider", len(profile_files))
        for profile_file in profile_files:
            _log.debug("Processing profile file: %s", profile_file)
            # GET PROFILE TIMESTAMP FROM pyglider FILENAME
            profile_timestamp = profile_file.stem.split("-", 1)[1]

            # CREATE FINAL ESD FILENAME
            outname = outdir / f"{glider_name}-{profile_timestamp}.nc"
            _log.debug("ESD filename: %s", outname)

            # CHECK WHETHER FINAL FILE ALREADY EXISTS
            if outname.exists() and not force:
                _log.warning(
                    "%s already exists. Use force=True to overwrite.",
                    outname,
                )
                continue
            
            # APPLY ESD-SPECIFIC METADATA
            with xr.open_dataset(
                profile_file,
                decode_times=False,
            ) as ds:
                ds_new = update_ngdac_profile_attributes(
                    ds,
                    deployment,
                    trajectory,
                )

                ds_new.to_netcdf(
                    outname,
                    mode="w",
                )


def sync_to_ngdac(
    local_dir: str | Path,
    *,
    host: str = defaults.NGDAC_HOST,
    username: str = defaults.NGDAC_USER,
    secret_id: str = defaults.SECRET_ID_NGDAC,
    project_id: str = defaults.GCP_PROJECT_ID,
    exclude_patterns: list[str] | str | None = None,
    log_file: str | Path | None = None,
    dry_run: bool = False,
) -> None:
    """Upload local glider profile files to the IOOS NGDAC FTPS server.

    Retrieves credentials from GCP Secret Manager, protects IOOS-managed
    metadata files (``deployment.json`` and ``wmoid.txt``), and performs an
    additive (non-deleting) FTPS sync via :func:`sync_directory_to_ftp`.

    Args:
        local_dir: Local directory path containing NGDAC profile NetCDF files.
        host: IOOS NGDAC FTPS host. Defaults to ``defaults.NGDAC_HOST``.
        username: IOOS NGDAC FTPS username. Defaults to ``defaults.NGDAC_USER``.
        secret_id: Secret Manager secret ID containing the FTP password.
            Defaults to ``defaults.SECRET_ID_NGDAC``.
        project_id: GCP project ID containing ``secret_id``. Defaults to
            ``defaults.GCP_PROJECT_ID``.
        exclude_patterns: Additional glob patterns to exclude from transfer.
            ``deployment.json`` and ``wmoid.txt`` are always excluded.
        log_file: Optional local file path where LFTP logs operations.
        dry_run: If ``True``, simulate the upload without transferring files.

    Raises:
        ImportError: If ``esdglider[gcp]`` dependencies are not installed.
        FileNotFoundError: If ``local_dir`` contains no ``*.nc`` files.
        ValueError: If LFTP arguments are unsafe or LFTP exits non-zero.
    """
    try:
        from esdglider.gcp import access_secret_version
    except ImportError as exc:
        raise ImportError(
            "Google Cloud dependencies are required to run this function. "
            "Install them with `pip install 'esdglider[gcp]'`."
        ) from exc

    _log.info(
        "Preparing sync to IOOS NGDAC (%s) for user %s",
        host,
        username,
    )

    # Get the file ID, which is also the remote directory path
    nc0 = next(Path(local_dir).glob("*.nc"), None)
    if nc0 is None:
        raise FileNotFoundError(f"No NetCDF files found in {local_dir}")
    with xr.open_dataset(nc0) as ds:
        remote_dir = ds.attrs["id"]
    _log.debug("remote_dir: %s", remote_dir)

    # Always protect IOOS-managed deployment metadata files
    combined_excludes = {"deployment.json", "wmoid.txt"}
    if exclude_patterns:
        if isinstance(exclude_patterns, str):
            combined_excludes.add(exclude_patterns)
        else:
            combined_excludes.update(exclude_patterns)

    ftp_password = access_secret_version(secret_id, project_id)

    sync_directory_to_ftp(
        local_dir=local_dir,
        remote_dir=remote_dir,
        host=host,
        username=username,
        password=ftp_password,
        exclude_patterns=sorted(combined_excludes),
        log_file=log_file,
        dry_run=dry_run,
        ssl_force=True,
        ssl_protect_data=True,
        timeout=30,
        max_retries=3,
    )


def _validate_lftp_arg(name: str, value: str) -> str:
    """Validate a string before interpolating it into a double-quoted LFTP script."""
    forbidden = ('"', "\n", "\r", "\x00", ";")
    if any(ch in value for ch in forbidden):
        raise ValueError(
            f"Unsafe character in LFTP parameter '{name}': {value!r}"
        )
    return value


def sync_directory_to_ftp(
    local_dir: str | Path,
    remote_dir: str | Path,
    host: str,
    username: str,
    password: str,
    *,
    exclude_patterns: list[str] | str | None = None,
    log_file: str | Path | None = None,
    dry_run: bool = False,
    ssl_force: bool = True,
    ssl_protect_data: bool = True,
    parallel: int = 1,
    timeout: int = 30,
    max_retries: int = 3,
) -> None:
    """Upload a local directory to a remote FTPS server using LFTP (append-only).

    Uploads new and modified files without deleting remote files that are
    absent locally (``--delete`` is intentionally omitted to prevent an
    incomplete local directory from wiping remote archives or server-managed
    metadata). Passes credentials through the ``LFTP_PASSWORD`` environment
    variable.

    Args:
        local_dir: Local directory path to upload from.
        remote_dir: Target directory path on the remote FTPS server.
        host: FTP server hostname or IP address.
        username: FTP account username.
        password: FTP account password.
        exclude_patterns: Glob pattern(s) to exclude from transfer.
        log_file: Optional local file path where LFTP writes transfer logs.
        dry_run: If ``True``, simulate the upload without transferring files.
        ssl_force: Whether to enforce FTP over TLS. Defaults to ``True``.
        ssl_protect_data: Whether to encrypt the data channel. Defaults to
            ``True``.
        parallel: Number of parallel file transfers. Defaults to ``1``.
        timeout: Connection and network timeout in seconds. Defaults to ``30``.
        max_retries: Maximum number of connection retries. Defaults to ``3``.

    Raises:
        FileNotFoundError: If ``lftp`` is not installed or ``local_dir`` does
            not exist.
        ValueError: If any interpolated LFTP argument contains unsafe
            characters or if ``lftp`` exits with a non-zero status code.
    """
    if not shutil.which("lftp"):
        _log.error("The 'lftp' binary was not found in PATH.")
        raise FileNotFoundError("The 'lftp' binary is not installed or not in PATH.")

    local_path = Path(local_dir).expanduser().resolve()
    if not local_path.is_dir():
        _log.error("Local directory does not exist: %s", local_path)
        raise FileNotFoundError(f"Local directory does not exist: {local_path}")

    remote_path = _validate_lftp_arg("remote_dir", Path(remote_dir).as_posix())
    safe_local = _validate_lftp_arg("local_dir", local_path.as_posix())
    safe_host = _validate_lftp_arg("host", host)
    safe_user = _validate_lftp_arg("username", username)

    if exclude_patterns is None:
        patterns: list[str] = []
    elif isinstance(exclude_patterns, str):
        patterns = [exclude_patterns]
    else:
        patterns = list(exclude_patterns)

    # Strictly additive upload: intentionally omit '--delete' so remote files
    # (historical profiles, deployment.json, wmoid.txt) are never deleted.
    mirror_opts = [
        "--reverse",
        "--ignore-time",
        "--verbose",
    ]

    if dry_run:
        _log.info("Running LFTP mirror in dry-run mode")
        mirror_opts.append("--dry-run")
    if parallel > 1:
        mirror_opts.append(f"--parallel={parallel}")
    for pat in patterns:
        safe_pat = _validate_lftp_arg("exclude_patterns", pat)
        mirror_opts.append(f'--exclude-glob "{safe_pat}"')

    if log_file:
        resolved_log = Path(log_file).expanduser().resolve()
        resolved_log.parent.mkdir(parents=True, exist_ok=True)
        safe_log = _validate_lftp_arg("log_file", resolved_log.as_posix())
        mirror_opts.append(f'--log="{safe_log}"')

    mirror_flags = " ".join(mirror_opts)
    ssl_force_str = "true" if ssl_force else "false"
    ssl_data_str = "true" if ssl_protect_data else "false"
    _log.debug("mirror flags:\n%s", mirror_flags)

    lftp_script = f"""
    set cmd:fail-exit true
    set net:max-retries {max_retries}
    set net:timeout {timeout}
    set ftp:ssl-force {ssl_force_str}
    set ftp:ssl-protect-data {ssl_data_str}

    open -u "{safe_user}" --env-password "{safe_host}"

    mirror {mirror_flags} "{safe_local}" "{remote_path}"

    quit
    """

    env = dict(os.environ, LFTP_PASSWORD=password)

    _log.info(
        "Starting append-only LFTP upload from %s to %s:%s (dry_run=%s)",
        local_path,
        host,
        remote_path,
        dry_run,
    )
    _log.debug("LFTP script:\n%s", lftp_script)

    retcode = subprocess.run(
        ["lftp"],
        input=lftp_script,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    if retcode.returncode != 0:
        _log.error("Error syncing via LFTP to %s: %s", host, retcode.stderr)
        raise ValueError(f"Unsuccessful LFTP sync with {host}: {retcode.stderr.strip()}")

    _log.info("Successfully completed append-only LFTP upload to %s.", host)
    if retcode.stdout:
        for line in retcode.stdout.strip().splitlines():
            _log.info("LFTP: %s", line)


def rsync_from_sfmc(
    local_dir: str | Path,
    remote_dir: str | Path,
    password: str,
) -> None:
    """
    Fetch files from the SFMC server via rsync using the account swoodman.

    Rsync is run with the specified local and remote directories, 
    using the provided password for authentication, 
    and with the flags `-aP --delete`.

    Parameters
    ----------
    local_dir : str | Path
        Local directory to store the fetched files.
    remote_dir : str | Path
        Remote directory on the SFMC server to fetch files from.
    password : str
        Password for the SFMC dockserver user.

    Raises
    ------
    ValueError
        If the rsync process exits with a non-zero status code.
    """
    target_path = Path(local_dir).expanduser().resolve()
    remote_dir = Path(remote_dir).as_posix()

    _log.info("Starting rsync with SFMC dockserver")

    sfmc_server_path = f"swoodman@sfmc.webbresearch.com:{remote_dir}/"
    ssh_cmd = "sshpass -e ssh -o StrictHostKeyChecking=accept-new"

    rsync_args = [
        "rsync",
        "-aP",
        "--delete",
        "-e", ssh_cmd,
        sfmc_server_path,
        f"{target_path.as_posix()}/",
    ]
    _log.debug("rsync_args: %s", rsync_args)

    env = dict(os.environ, SSHPASS=password)

    _log.info("Starting rsync from SFMC server...")
    retcode = subprocess.run(
        rsync_args,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if retcode.returncode != 0:
        _log.error("Error rsyncing with SFMC dockserver: %s", retcode.stderr)
        raise ValueError(f"Unsuccessful rsync with SFMC dockserver: {retcode.stderr.strip()}")

    _log.info("Successfully completed rsync from SFMC.")


def download_from_sfmc(
    local_dir: str | Path,
    glider_name: str,
    client_id: str,
    client_secret: str,
    *,
    host: str = defaults.SFMC_HOST,
    folder: str = "from-glider",
    file_filter: str = "*",
    verify_ssl: bool = False,
    timeout: int = 120,
) -> None:
    """Download files for a glider from the SFMC REST API into a local directory.

    Authenticates against ``POST /sfmc/api/signin`` using the provided API
    client credentials, downloads a zip archive of matching files from
    ``GET /sfmc/api/v1/download-glider-files/{glider_name}/{folder}``, and
    extracts the archive into ``local_dir`` additively (existing local files
    not present in the archive are preserved, and existing non-empty files are
    never overwritten by 0-byte files).

    Args:
        local_dir: Local directory where downloaded files will be extracted.
        glider_name: Glider name registered in SFMC (for example,
            ``"calanus"``).
        client_id: SFMC REST API client ID.
        client_secret: SFMC REST API client secret.
        host: SFMC server hostname. Defaults to ``defaults.SFMC_HOST``.
        folder: Remote SFMC glider folder to download. Defaults to
            ``"from-glider"``.
        file_filter: Wildcard filter for files to download. Defaults to
            ``"*"``.
        verify_ssl: Whether to verify the SFMC TLS certificate chain. Defaults
            to ``False`` because SFMC serves an incomplete/self-signed
            certificate chain.
        timeout: HTTP request timeout in seconds for the download. Defaults to
            ``120``.

    Raises:
        ImportError: If ``requests`` is not installed.
        ValueError: If authentication fails, the download fails, or the
            response is not a valid zip archive.
    """
    try:
        import requests
        import urllib3
    except ImportError as exc:
        raise ImportError(
            "The 'requests' package is required to download from the SFMC API. "
            "Install it with `pip install 'esdglider[gcp]'`."
        ) from exc

    if not verify_ssl:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    target_path = Path(local_dir).expanduser().resolve()
    target_path.mkdir(parents=True, exist_ok=True)

    _log.info(
        "Authenticating with SFMC REST API (%s) for glider %s",
        host,
        glider_name,
    )
    signin_url = f"https://{host}/sfmc/api/signin"
    try:
        signin_resp = requests.post(
            signin_url,
            json={"clientId": client_id, "secret": client_secret},
            timeout=30,
            verify=verify_ssl,
        )
        signin_resp.raise_for_status()
        token = signin_resp.json()["token"]
    except (requests.RequestException, KeyError, ValueError) as exc:
        _log.error("SFMC REST API authentication failed: %s", exc)
        raise ValueError(f"SFMC REST API authentication failed: {exc}") from exc

    download_url = (
        f"https://{host}/sfmc/api/v1/download-glider-files/"
        f"{glider_name}/{folder}"
    )
    headers = {"Authorization": f"Bearer {token}"}
    params = {"filter": file_filter}

    _log.info(
        "Downloading %s files for glider %s from SFMC REST API",
        folder,
        glider_name,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        zip_path = Path(tmp_dir) / f"{glider_name}-{folder}.zip"
        try:
            with requests.get(
                download_url,
                headers=headers,
                params=params,
                stream=True,
                timeout=timeout,
                verify=verify_ssl,
            ) as resp:
                resp.raise_for_status()
                with zip_path.open("wb") as out_f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            out_f.write(chunk)
        except requests.RequestException as exc:
            _log.error("Error downloading from SFMC REST API: %s", exc)
            raise ValueError(
                f"Unsuccessful download from SFMC REST API: {exc}"
            ) from exc

        if not zipfile.is_zipfile(zip_path):
            msg = (
                f"SFMC REST API response for {glider_name}/{folder} "
                "was not a valid zip archive"
            )
            _log.error(msg)
            raise ValueError(msg)

        extracted_count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                dest_path = (target_path / Path(member.filename).name).resolve()
                if dest_path.parent != target_path:
                    raise ValueError(
                        f"Unsafe zip member path in SFMC archive: {member.filename}"
                    )
                if (
                    member.file_size == 0
                    and dest_path.exists()
                    and dest_path.stat().st_size > 0
                ):
                    _log.warning(
                        "Skipping 0-byte SFMC file '%s' to preserve existing "
                        "non-empty local file.",
                        dest_path.name,
                    )
                    continue
                with zf.open(member, "r") as src, dest_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_count += 1

    if extracted_count == 0:
        _log.warning(
            "SFMC archive for %s/%s contained 0 files; existing local files "
            "were preserved.",
            glider_name,
            folder,
        )
    else:
        _log.info(
            "Successfully downloaded and extracted %d files from SFMC for %s.",
            extracted_count,
            glider_name,
        )
