# import datetime
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import pytz

from esdglider import utils

# from glidertools.optics import sunset_sunrise
# from timezonefinder import TimezoneFinder


_log = logging.getLogger(__name__)

def get_solocam_dt(
    path: str | Path, 
    format: str = "%Y:%m:%d %H:%M:%S"
)->pd.DataFrame:
    """
    Parse solocam (imagery) filename to return associated datetime
    Requires index of start of datetime part of string

    Parameters
    ----------
    path : str
        Full filename of the image metadata file. This file will be read via:
        `pd.read_json(path, lines=True)`
    format : str
        format passed to datetime.strptime

    Returns
    -------
        A pandas dataframe with 3 columns:
        - img_file: the image file name, dtype str
        - img_dir: the image directory name, dtype str
        - time: the image datetime, dtype datetime64[s]
    """

    _log.info("Reading image metadata file from %s", path)
    img_meta_df = pd.read_json(path, lines=True)

    # Verbosely filter out rows with an error message
    if "error" in img_meta_df.columns:
        img_meta_df_e = img_meta_df[img_meta_df["error"].notna()]
        _log.warning(
            "Found %d rows with errors in the image metadata file",
            img_meta_df_e.shape[0],
        )
        _log.warning(
            "Image names with errors:\n%s", 
            "\n    ".join(img_meta_df_e["n"].values)
        )

        img_meta_df = img_meta_df[~img_meta_df["error"].notna()]
    else:
        _log.debug("No error column found in image metadata file")

    # Check that all image names have the same string length
    imagery_files = list(img_meta_df["n"].values)
    utils.check_string_length(imagery_files)

    # Create output dataframe with image file name, directory, and datetime
    df_columns = {
        "n": "img_file", 
        "p": "img_dir", 
        "dt": "time_str", 
    }
    df = (
        img_meta_df
        .rename(columns=df_columns)
        .sort_values(by="img_file", ignore_index=True)
    )
    df["time_dt"] = df['time_str'].apply(lambda x: datetime.strptime(x, format))
    df["time"] = df["time_dt"].astype("datetime64[s]")

    return df[["img_file", "img_dir", "time"]]


def imagery_timeseries(ds, img_paths):
    """
    Matches up imagery files with data from pyglider by imagery filename
    Uses interpolated variables (hardcoded in function)
    Returns data frame with imagery+timeseries information

    Parameters
    ----------
    ds : xarray Dataset
        science timeseries NetCDF
    img_paths : dict
        dictionary of image paths, from paths.get_path_imagery

    Returns
    -------
        DataFrame: pd.DataFrame of imagery timeseries
    """

    # imagedir = img_paths["imagedir"]
    metadir = img_paths["metadir"]
    ancdir = img_paths["ancdir"]
    
    _log.info(
        "Creating imagery ancillary data file for %s", 
        utils.get_deployment_name(ds)
    )
    # _log.info(f"Using images directory {imagedir}")
    _log.info("Using image metadata directory %s", metadir)

    csv_file =  img_paths["imgcsv"]
    if os.path.isfile(csv_file):
        _log.info("Deleting old imagery ancillary data file: %s", csv_file)
        os.remove(csv_file)


    # --------------------------------------------
    # Extract info from imagery file names
    _log.debug("Processing imagery file names")
    if not os.path.isfile(img_paths["imgmetapath"]):
        _log.error("Image metadata file not found: %s", img_paths['imgmetapath'])
        _log.error("Exiting function")
        return
    
    df = get_solocam_dt(img_paths["imgmetapath"])

    # --------------------------------------------
    # Create ancillary data file
    _log.info("Interpolating glider data to image timestamps")
    vars_toignore = [
        "profile_index",
        "profile_direction",
        "trajectory", 
        "distance_over_ground",
        "waypoint_latitude",
        "waypoint_longitude",
        "water_velocity_eastward",
        "water_velocity_northward",
    ]
    vars_list = [var for var in ds.data_vars if var not in vars_toignore]
    qc_vars = [var for var in vars_list if var.endswith("_qc")]
    linear_vars = [var for var in vars_list if not var.endswith("_qc")]

    ds_prof = ds[["profile_index", "profile_direction"]]
    # ds_interp = ds.interp(time=df.time.values)

    # Must filter df.time for times >= start of ds_prof.time
    img_times = df.time[df.time >= min(ds_prof.time.values)].values
    ds_sel = ds_prof.reindex(time=img_times, method="pad")
    df = df.join(ds_sel.to_pandas(), on="time", how="left")
    target_times = df.time.values

    # Perform linear interpolation for continuous variables
    # This natively returns NaN for any point surrounded by or adjacent to NaN
    # This is what we want, because the timeseries has had max_gap applied
    _log.info("Interpolating continuous environmental data (linear)")
    ds_linear = ds[linear_vars].interp(
        time=target_times,
        method="linear",
        kwargs={"fill_value": np.nan},
    )
    for var in linear_vars:
        df[var] = ds_linear[var].values

    # Perform nearest-neighbor interpolation for QC flags
    if qc_vars:
        _log.info("Interpolating QC flags (nearest-neighbor)")
        ds_qc = ds[qc_vars].interp(
            time=target_times,
            method="nearest",
            kwargs={"fill_value": np.nan},
        )
        for var in qc_vars:
            df[var] = ds_qc[var].values
    # _log.info("Interpolating QC flags (nearest-neighbor)")
    # ds_nearest = ds.interp(
    #     time=df.time.values,
    #     method="nearest",
    #     kwargs={"fill_value": np.nan},
    # )

    # # Add variables to output data frame
    # for var in vars_list:
    #     _log.debug(f"Interpolating var {var}")
    #     if var not in list(ds_linear.keys()):
    #         _log.debug(f"{var} not present in ds - skipping interp")
    #         continue
    #     if var.endswith("_qc"):
    #         df[var] = ds_nearest[var].values
    #     else:
    #         df[var] = ds_linear[var].values


    _log.info("Determining mask for invalid values")
    time_mask = (
        ~np.isnan(ds_linear["time"])
        & ~np.isnan(ds_linear["latitude"])
        & ~np.isnan(ds_linear["longitude"])
    )
    ds_linear_ll = ds_linear.where(time_mask, drop=True)

    # Calculate sunrise and sunset
    su, sd, tl = get_sunrise_sunset(
        time=ds_linear_ll["time"].values,
        lat=ds_linear_ll["latitude"].values,
        lon=ds_linear_ll["longitude"].values,
    )

    su_full = np.full(ds_linear.time.shape[0], np.nan, dtype="datetime64[us]")
    sd_full = np.full(ds_linear.time.shape[0], np.nan, dtype="datetime64[us]")
    tl_full = np.full(ds_linear.time.shape[0], np.nan, dtype="datetime64[us]")

    su_full[time_mask] = su
    sd_full[time_mask] = sd
    tl_full[time_mask] = tl

    df["sunrise_local"] = su_full
    df["sunset_local"] = sd_full
    df["time_local"] = tl_full

    # --------------------------------------------
    # Export ancillary data file
    utils.mkdir_pass(ancdir)
    _log.info(f"Writing imagery ancillary data to: {csv_file}")
    df.to_csv(csv_file, index=False)

    return df


def extract_deployment_metadata(image_path: str | Path, deployment_name: str):
    """Extract deployment-wide metadata from a local image file.

    The result includes the deployment name, image dimensions, format, color
    mode, and available EXIF tags. Byte-valued EXIF tags are decoded, and
    rational values are converted to floats.

    Args:
        image_path: Path to the image used for deployment metadata.
        deployment_name: Name assigned to the deployment.

    Returns:
        A dictionary containing ``Deployment``, ``Height``, ``Width``,
        ``Format``, ``Mode``, and any readable EXIF tags. If the image cannot
        be read, returns a dictionary with ``file`` and ``error`` fields.
    """
    return _extract_deployment_metadata(
        image_path, deployment_name, str(image_path),
    )


def extract_deployment_metadata_from_stream(
    image_file: BinaryIO,
    deployment_name: str,
    image_name: str,
):
    """Extract deployment-wide metadata from an open image stream.

    Reads the same dimensions, format, color mode, and EXIF tags as
    ``extract_deployment_metadata``. This form supports seekable streams,
    such as Cloud Storage blob readers, without requiring a local image file.

    Args:
        image_file: Seekable binary stream containing the image.
        deployment_name: Name assigned to the deployment.
        image_name: Source image name used in logs and any error result.

    Returns:
        A dictionary containing ``Deployment``, ``Height``, ``Width``,
        ``Format``, ``Mode``, and any readable EXIF tags. If the image cannot
        be read, returns a dictionary with ``file`` and ``error`` fields.
    """
    return _extract_deployment_metadata(
        image_file, deployment_name, image_name,
    )


def _extract_deployment_metadata(
    image_source: str | Path | BinaryIO,
    deployment_name: str,
    image_name: str,
):
    """Read deployment metadata from a path or seekable binary stream.

    Opens the image with Pillow, gathers its basic image properties and EXIF
    tags, and converts values to JSON-compatible forms where needed.

    Args:
        image_source: Local image path or seekable binary image stream.
        deployment_name: Name assigned to the deployment.
        image_name: Source image name for logging and error results.

    Returns:
        Deployment metadata, or a ``file``/``error`` dictionary if image
        metadata cannot be read.
    """
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image metadata extraction. "
            "Install it with `pip install pillow`."
        ) from exc

    _log.info("Extracting deployment-level metadata from %s", image_name)
    try:
        with Image.open(image_source) as img:
            global_metadata = {
                "Deployment": deployment_name,
                "Height": img.height,
                "Width": img.width,
                "Format": img.format,
                "Mode": img.mode,
            }

            exifdata = img.getexif()
            for tagid in exifdata:        
                # Get the tag name
                tagname = TAGS.get(tagid, tagid)

                # Get the value, and format it
                value = exifdata.get(tagid)
                # _log.debug(f"{tagname}: {value}")
                if isinstance(value, bytes):
                    value = value.decode(errors='ignore').strip('\x00')
                elif hasattr(value, 'numerator'):
                    value = float(value) # type: ignore

                global_metadata[str(tagname)] = value

    except Exception as exc:  # noqa: BLE001
        _log.error(
            "Failed to extract global metadata from %s: %s", image_name, exc,
        )
        global_metadata = {"file": image_name, "error": str(exc)}

    return global_metadata


def extract_image_metadata(image_path: Path):
    """Extract the image filename, parent directory, and capture time.

    The capture time is read from EXIF ``DateTimeOriginal`` (tag 36867), with
    ``DateTime`` (tag 306) used as a fallback.

    Args:
        image_path: Path to the source image.

    Returns:
        A dictionary with ``n`` (filename), ``p`` (immediate parent
        directory), and ``dt`` (capture time or ``UNKNOWN``). If the image
        cannot be read, returns ``n`` and an ``error`` field.
    """
    return _extract_image_metadata(
        image_path, image_path.name, image_path.parent.name,
    )


def extract_image_metadata_from_stream(
    image_file: BinaryIO,
    image_name: str,
    parent_name: str,
):
    """Extract the image filename, parent directory, and capture time.

    Reads EXIF ``DateTimeOriginal`` (tag 36867), falling back to ``DateTime``
    (tag 306), from a seekable stream such as a Cloud Storage blob reader.

    Args:
        image_file: Seekable binary stream containing the image.
        image_name: Image filename to write to the metadata record.
        parent_name: Immediate parent directory name to write to the record.

    Returns:
        A dictionary with ``n`` (filename), ``p`` (immediate parent
        directory), and ``dt`` (capture time or ``UNKNOWN``). If the image
        cannot be read, returns ``n`` and an ``error`` field.
    """
    return _extract_image_metadata(image_file, image_name, parent_name)


def _extract_image_metadata(
    image_source: Path | BinaryIO,
    image_name: str,
    parent_name: str,
):
    """Read per-image capture time from a path or seekable binary stream.

    The JSONL record retains the source image's filename and immediate parent
    directory. Capture time comes from EXIF ``DateTimeOriginal`` (tag 36867),
    falling back to ``DateTime`` (tag 306).

    Args:
        image_source: Local image path or seekable binary image stream.
        image_name: Image filename to include in the record.
        parent_name: Immediate parent directory name to include in the record.

    Returns:
        A metadata record with ``n``, ``p``, and ``dt`` fields, or an ``n`` and
        ``error`` record when image metadata cannot be read.
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image metadata extraction. "
            "Install it with `pip install pillow`."
        ) from exc
    
    try:
        with Image.open(image_source) as img:
            exifdata = img.getexif()
            
            # Extract just the datetime
            # Tag 36867 is DateTimeOriginal
            dt = exifdata.get(36867) or exifdata.get(306) # Fallback to DateTime
            
            if hasattr(dt, 'decode'): 
                dt = dt.decode() # type: ignore
            dt_str = str(dt).strip('\x00') if dt else "UNKNOWN"

            return {
                "n": image_name,
                "p": parent_name,
                "dt": dt_str                     # DateTime
            }
        
    except Exception:  # noqa: BLE001
        return {"n": image_name, "error": "failed"}


def generate_osi_manifest(
    jsonl_filepath: str | Path,
    output_filepath: str | Path,
    target_dirs: set[str] | list[str],
    base_uri: str,
    log_interval: int = 10000
) -> None:
    """
    Streams a JSONL file line-by-line, 
    filters by directory, and writes a streaming
    JSON manifest format without holding the full dataset in memory.

    This function generates an image manifest compatible with the
    Optics SI (OSI) DAG Pipelines. 

    Parameters
    ----------
    jsonl_filepath : str | Path
        Path to the input JSONL file containing image metadata.
    output_filepath : str | Path
        Path to the output JSON manifest file.
    target_dirs : set[str] | list[str]
        Directories to include in the manifest.
    base_uri : str
        Base URI for constructing image URLs.
    log_interval : int, optional
        Interval for logging progress, by default 10000.

    Returns
    -------
    None
    """
    _log.info("Generating OSI manifest using file: '%s'", jsonl_filepath)

    # jsonl_filepath = str(jsonl_filepath)
    # output_filepath = str(output_filepath)

    target_dirs_set = set(target_dirs)
    _log.debug("Target directories to filter: %s", target_dirs_set)

    total_lines = 0
    matched_count = 0
    malformed_count = 0

    try:
        with open(jsonl_filepath, "r", encoding="utf-8") as infile, \
             open(output_filepath, "w", encoding="utf-8") as outfile:
            
            outfile.write('{"instances": [{"input_images": [')
            
            is_first_match = True
            
            for line in infile:
                total_lines += 1
                
                # Log progress periodically for large files
                if total_lines % log_interval == 0:
                    _log.debug(
                        "Processed %d lines... (%d matches found so far)", 
                        total_lines, 
                        matched_count
                    )
                
                line = line.strip()
                if not line or not line.startswith('{'):
                    continue
                
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    malformed_count += 1
                    _log.warning(
                        "Line %d: Malformed JSON syntax. Skipping.", 
                        total_lines
                    )
                    continue
                
                # Check target filter
                if data.get("p") in target_dirs_set:
                    file_name = data.get("n")
                    dir_name = data.get("p")
                    
                    if not file_name:
                        _log.warning(
                            "Line %d: Missing filename key 'n'. Skipping.", 
                            total_lines
                        )
                        continue

                    uri = f"{base_uri}/{dir_name}/{file_name}"
                    
                    if not is_first_match:
                        outfile.write(",\n")
                    else:
                        is_first_match = False
                    
                    outfile.write(f'"{uri}"')
                    matched_count += 1

            outfile.write(']}]}')

        _log.debug("Total lines read: %d", total_lines)
        _log.info(
            "Processing complete. Total matched records: %d. Written to '%s'", 
            matched_count,
            output_filepath
        )
        if malformed_count > 0:
            _log.warning("Encountered %d malformed or skipped lines.", malformed_count)

    except FileNotFoundError:
        _log.error("Input file not found at: '%s'", jsonl_filepath)
        raise
    except Exception as e:
        _log.error("An unexpected error occurred on line %d: %s", total_lines, str(e))
        raise


def get_unique_directories(jsonl_path: str) -> list[str]:
    """
    Extracts unique directory names ('p' key) from a JSONL file.

    Parameters
    ----------
        jsonl_path (str): Path to the input JSONL file.

    Returns
    -------
        list[str]: A list of unique directory names extracted from the JSONL file.
    """
    unique_dirs = set()
    _log.info(f"Processing JSONL file: {jsonl_path}")

    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if 'p' in data:
                        unique_dirs.add(data['p'])
                except json.JSONDecodeError as e:
                    _log.warning(
                        "Skipping invalid JSON on line %d: %s", 
                        line_number, 
                        e
                    )

        _log.info(
            "Successfully extracted %d unique directory name(s).", 
            len(unique_dirs)
        )
    except Exception as e:
        _log.error("Failed to read file at %s: %s", jsonl_path, e)
        raise

    return sorted(unique_dirs)


def get_utc_offset_integer(
    timezone_name: str, 
    dt_object: datetime, 
    is_dst: bool | None = None
) -> int | None:
    """
    Returns the integer UTC offset in hours for a given Olsen (IANA) timezone
    and a specific datetime object.
    Adapted from Gemini

    Parameters
    ----------
    timezone_name: str
        The Olsen (IANA) time zone name (e.g., 'America/New_York').
    dt_object : datetime.datetime
        A datetime object representing the point in time for which to calculate the offset
    is_dst : boolean | None (default None)
        Passed to pytz's localize. 'None' allows pytz to determine DST

    Returns
    -------
    int | None
        The UTC offset, in hours as an integer, for the given timezone and date, 
        or None if there is an error
    """

    try:
        tz = pytz.timezone(timezone_name)
        localized_dt = tz.localize(dt_object, is_dst=is_dst)
        offset_timedelta = localized_dt.utcoffset()
        # Convert timedelta to total seconds and then to hours
        offset_hours = int(offset_timedelta.total_seconds() / 3600)  # type: ignore
        return offset_hours
    except pytz.UnknownTimeZoneError:
        _log.error("Error: Unknown time zone '%s'.", timezone_name)
        return None
    except Exception as e:  # noqa: BLE001
        _log.error("An error occurred: %s", e)
        return None


def get_sunrise_sunset(time, lat, lon):
    """
    Heavily based on GliderTools.optics.sunset_sunrise.
    The glidertools function calculates the local sunrise/sunset of the
    glider location using the Skyfield package.
    However, it does not account for the local time, and thus the
    joined sunrise/sunset times are often not right for the given local day.
    Would like to submit this as a PR to GliderTools, but have
    not had the bandwidth.

    Currently, this function groups the timestamps by local day,
    and calculates the mean lat/lon. These are passed to the skyfield package
    to calculate a single sunrise/sunset for each day, rather than calculating
    sunrise/sunset for each individual point. Thus, this assumes the glider
    doesn't travel far enough in one day to make the sunrise/sunset
    meaningfully different for different points during that day.

    If there is a 'polar' sunrise/sunset, i.e. the sun doesn't actually
    rise or set as defined by skyfield,
    then a nan is returned for sunrise/sunset for that day.

    Specifically:
    1) Calculates local timezone string for each image using timezonefinder,
        lat, and lon. because of the grouping (described next), if there are
        multiple timezones the most common is chosen
    2) Groups the image timestamps by local day,
        and calculates the mean lat/lon for each day.
        This greatly reduces the processing time required for the calculations,
        vs calculating a sunrise/sunset for each individual timestamp.
    3) For each day timestamp, which has a local time of 00:00:00:
        - Calculate the UTC time.
        - Use skyfield to calculate any sunrises/sunsets for the given lat/lon,
        between the UTC time, and the UTC time + one day. This guarantees
        there will be exactly one sunrise and one sunset in the given window.
        If there is a 'polar' sunrise or sunset, return nan.
        Add these values to the grouped data frame.
    4) Left join the original data frame and the grouped data frame
        (with sunrise/sunset times) by local day.
    5) Return sunrise_local, sunset_local, time_local

    Parameters
    ----------
    time: numpy.ndarray or pandas.Series
        The date & time array in a numpy.datetime64 format, in UTC.
        This parameter cannot have nans.
    lat: numpy.ndarray or pandas.Series
        The latitude of the glider position. This parameter cannot have nans.
    lon: numpy.ndarray or pandas.Series
        The longitude of the glider position. This parameter cannot have nans.

    Returns
    -------
    All arrays are of the same length as input time, and of type datetime64[s]

    sunrise: numpy.ndarray
        An array of the sunrise times, in local time.
    sunset: numpy.ndarray
        An array of the sunset times, in local time.
    local time: numpy.ndarray
        An array of the calculated local times.
    """

    try:
        from skyfield import almanac, api
        from timezonefinder import TimezoneFinder
    except ImportError as exc:
        raise ImportError(
            "Skyfield and TimezoneFinder are required for sunrise/sunset calculations. "
            "Install them with `pip install 'esdglider[optics]'`."
        ) from exc

    ts = api.load.timescale()
    eph = api.load("de421.bsp")
    sun = eph["Sun"]

    # Determine local timezones
    _log.info("Calculating local timezone string")
    tf = TimezoneFinder()
    tz_all = np.array([tf.timezone_at(lat=i, lng=j) for i, j in zip(lat, lon)])

    # Establish working dataframe, and convert times to local
    df = pd.DataFrame.from_dict(
        {"time": time, "lat": lat, "lon": lon},
    )
    df["time"] = df["time"].dt.tz_localize("UTC")

    uq, counts = np.unique(tz_all, return_counts=True)
    if uq.shape[0] == 1:
        tz = uq[0]
    else:
        _log.warning("The points span multiple timezones. Using the most frequent tz")
        _log.warning("unique %s ", uq)
        _log.warning("counts %s ", counts)
        tz = uq[np.argmax(counts)]
    _log.info("Timezone '%s'", tz)

    # Calculate a column for local day
    df["time_local"] = df["time"].dt.tz_convert(tz.item())
    df["day_local"] = (
        df["time_local"].dt.tz_localize(None).values.astype("datetime64[D]") # type: ignore
    ) 

    # Group by local day
    grp_avg = (
        df.groupby(pd.Grouper(key="time_local", freq="D"))
        .mean(numeric_only=False)
        .reset_index(drop=False)
    )
    grp_avg["time_utc"] = grp_avg["time_local"].dt.tz_convert("UTC")

    # Caluclate and save relevant sunrises and sunsets
    sunrise_list = []
    sunset_list = []
    for n, row in grp_avg.iterrows():
        _log.debug("n %s", n)
        _log.debug("row %s", row)
        observer = eph["Earth"] + api.wgs84.latlon(row["lat"], row["lon"])
        date = row["time_utc"]

        t0 = ts.utc(date.year, date.month, date.day, date.hour)
        t1 = ts.utc(date.year, date.month, date.day + 1, date.hour)

        tu, yu = almanac.find_risings(observer, sun, t0, t1)
        td, yd = almanac.find_settings(observer, sun, t0, t1)

        # Since the times span exactly 24hrs, we assume there will be exactly
        # one each sunrise/sunset. But might as well check
        if (len(tu) != 1) or (len(td) != 1):
            _log.warning("An almanac output has a length of not one")
            _log.warning("row %s", row)

        # Sunrise
        if yu:
            su_local = pd.to_datetime(tu.utc_iso(" ")).tz_convert(tz)
        else:
            _log.debug("polar sunrise")
            su_local = np.nan
        sunrise_list.append(su_local)

        # Sunset
        if yd:
            sd_local = pd.to_datetime(td.utc_iso(" ")).tz_convert(tz)
        else:
            _log.debug("polar sunset")
            sd_local = np.nan
        sunset_list.append(sd_local)

    # Join local sunrise/sunset with data by local day
    sunrise_local = np.array(sunrise_list).squeeze()
    sunset_local = np.array(sunset_list).squeeze()
    grp_avg["sunrise_local"] = sunrise_local
    grp_avg["sunset_local"] = sunset_local
    grp_avg_tojoin = grp_avg[["day_local", "sunrise_local", "sunset_local"]]

    # Coerce to np.datetime64, while maintaining local timezone
    df_out = pd.merge(df, grp_avg_tojoin, how="left", on="day_local")
    sunrise_local = (
        df_out["sunrise_local"].dt.tz_localize(None).to_numpy().astype("datetime64[s]")
    )
    sunset_local = (
        df_out["sunset_local"].dt.tz_localize(None).to_numpy().astype("datetime64[s]")
    )
    time_local = (
        df_out["time_local"].dt.tz_localize(None).to_numpy().astype("datetime64[s]")
    )

    return sunrise_local, sunset_local, time_local