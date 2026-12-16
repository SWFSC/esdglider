# functions for real-time processing in GCP

import json
import logging
import re
import shutil
from pathlib import Path

from esdglider import defaults, gcp, utils
from esdglider.slocum import pipeline

_log = logging.getLogger(__name__)


def sync_sfmc_deployment(
    deployment_name: str,
    bucket_name: str,
    sfmc_path: str | Path,
    cache_path: str | Path,
    secret_id: str = defaults.SECRET_ID_SFMC,
    # TODO(sfmc-secret-prod): Switch default back to defaults.GCP_PROJECT_ID
    # once 'sfmc-api-gliderviewer' is created in ggn-nmfs-swfscesd-prod-1.
    project_id: str = defaults.SFMC_SECRET_PROJECT_ID,
) -> None:
    """
    Sync files from SFMC and distribute them to local cache and GCS buckets.

    Parameters
    ----------
    deployment_name : str
        The name of the deployment.
    bucket_name : str
        The name of the GCS data bucket.
    sfmc_path : str | Path
        The local path to store downloaded SFMC files.
    cache_path : str | Path
        The local path to the cache file directory.
    secret_id : str, optional
        The Secret Manager secret ID containing the SFMC REST API JSON
        credentials (``{"clientId": ..., "secret": ...}``). Defaults to
        ``defaults.SECRET_ID_SFMC``.
    project_id : str, optional
        The GCP project ID containing the secret. Defaults to
        ``defaults.SFMC_SECRET_PROJECT_ID``.

    Raises
    ------
    FileNotFoundError
        If the cache destination path does not exist.
    ValueError
        If the SFMC secret payload is not valid JSON containing ``clientId``
        and ``secret``.
    """
    _log.info("Starting SFMC deployment sync for %s", deployment_name)
    year = utils.get_path_year(deployment_name)

    # 1a. Create sfmc deployment directory
    sfmc_local_path = Path(sfmc_path).expanduser().resolve() / f"sfmc-{deployment_name}"
    sfmc_local_path.mkdir(parents=True, exist_ok=True)

    # 1b. Determine glider name for the SFMC REST API
    glider = utils.get_glider_name(deployment_name)

    # 1c. Retrieve SFMC API credentials from Secret Manager
    raw_secret = gcp.access_secret_version(secret_id, project_id)
    try:
        sfmc_creds = json.loads(raw_secret)
        client_id = sfmc_creds["clientId"]
        client_secret = sfmc_creds["secret"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        msg = (
            f"Secret '{secret_id}' in project '{project_id}' must be a JSON "
            "object with 'clientId' and 'secret' keys."
        )
        _log.error(msg)
        raise ValueError(msg) from exc

    # 2. Ingest files from SFMC via REST API
    pipeline.download_from_sfmc(
        local_dir=sfmc_local_path,
        glider_name=glider,
        client_id=client_id,
        client_secret=client_secret,
    )

    # 3. Check for unexpected file extensions
    sfmc_file_ext = utils.find_extensions(sfmc_local_path)
    file_ext_expected = {".cac", ".CAC", ".sbd", ".tbd", ".ad2", ".ccc", ".scd", ".tcd", ".cam"}
    file_ext_unk = sfmc_file_ext.difference(file_ext_expected)
    if file_ext_unk:
        _log.warning(
            "Files with the following unexpected extensions (%s) "
            "were downloaded from SFMC and will not be organized or uploaded.",
            ", ".join(file_ext_unk),
        )

    # 4. Cache file management
    target_cache_path = Path(cache_path).expanduser().resolve()
    if not target_cache_path.is_dir():
        _log.error("Cache path does not exist: %s", target_cache_path)
        raise FileNotFoundError(f"Cache path does not exist: {target_cache_path}")

    pattern = re.compile(r"\.[Cc][AaCc][Cc]$")
    _log.info("Processing cache files matching regex: %s", pattern.pattern)

    for item in sfmc_local_path.iterdir():
        if item.is_file() and pattern.search(item.name):
            destination = target_cache_path / item.name
            if not destination.exists():
                shutil.copy(str(item), str(destination))
                _log.info("Copied cache file %s to %s", item.name, destination)
            else:
                _log.debug("Skipped cache file (already exists): %s", item.name)

    # 5. Stage and sync binary files to GCS
    bucket_stbd_prefix = (Path(year) / deployment_name / "binary/rt").as_posix()
    _stage_and_sync_to_gcs(
        file_extensions=sfmc_file_ext,
        ext_regex=r"\.[SsTt]bd$",
        subdir_name="stbd",
        local_path=sfmc_local_path,
        bucket_name=bucket_name,
        gcs_prefix=bucket_stbd_prefix,
        rsync_delete=True,
    )


def _stage_and_sync_to_gcs(
    file_extensions: set[str],
    ext_regex: str,
    subdir_name: str,
    local_path: str | Path,
    bucket_name: str,
    gcs_prefix: str,
    rsync_delete: bool = True,
) -> None:
    """
    Move matching files into a staging subdirectory and sync that directory to GCS.

    Parameters
    ----------
    file_extensions : set[str]
        Set of all file extensions present in the local directory.
    ext_regex : str
        Regular expression pattern to match specific file extensions.
    subdir_name : str
        Name of the staging subdirectory.
    local_path : str | Path
        Path to the local directory containing source files.
    bucket_name : str
        Name of the GCS bucket.
    gcs_prefix : str
        Prefix path within the GCS bucket.
    rsync_delete : bool, optional
        Whether to delete unmatched files at the GCS destination (default is True).
    """
    base_path = Path(local_path).expanduser().resolve()
    pattern = re.compile(ext_regex)

    _log.info(
        "Performing real-time file management for regex '%s' in %s",
        ext_regex,
        base_path,
    )

    if any(pattern.search(ext) for ext in file_extensions):
        subdir_path = base_path / subdir_name
        subdir_path.mkdir(exist_ok=True)

        _log.info("Moving %s files to %s", subdir_name, subdir_path)
        for item in base_path.iterdir():
            if item.is_file() and pattern.search(item.suffix):
                shutil.move(item, subdir_path / item.name)

        _log.info("Syncing %s files to gs://%s/%s", subdir_name, bucket_name, gcs_prefix)
        gcp.sync_directory_to_gcs(
            local_dir=subdir_path,
            bucket_name=bucket_name,
            gcs_prefix=gcs_prefix,
            delete=rsync_delete,
        )
    else:
        _log.info("No %s files found to process.", subdir_name)
        