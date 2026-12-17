# functions for real-time processing in GCP

import json
import logging
import re
import shutil
import tempfile
from pathlib import Path

from esdglider import defaults, gcp, utils
from esdglider.slocum import pipeline

_log = logging.getLogger(__name__)


def sync_sfmc_deployment(
    deployment_name: str,
    bucket_name: str,
    sfmc_path: str | Path | None = None,
    cache_path: str | Path | None = None,
    secret_id: str = defaults.SECRET_ID_SFMC,
    project_id: str = defaults.GCP_PROJECT_ID,
) -> None:
    """Sync files from SFMC via REST API into local cache and GCS buckets.

    Downloads ``from-glider`` files into an ephemeral temporary directory so
    each run is stateless (no persistent local ``~/sfmc`` mirror is kept),
    copies new cache files into ``cache_path``, and uploads binary files to GCS
    in append-only mode (``delete=False``) using content-aware CRC32c/size
    conflict resolution.

    Args:
        deployment_name: Unique identifier for the deployment
            (for example, ``"calanus-20261007"``).
        bucket_name: Name of the target GCS data-in bucket.
        sfmc_path: Deprecated and ignored; retained only for backward
            compatibility with existing callers. Files are always downloaded
            into an ephemeral temporary directory.
        cache_path: Local directory where Slocum cache files (``.cac``,
            ``.CAC``, ``.ccc``) are copied if not already present.
        secret_id: Secret Manager secret ID containing the SFMC REST API JSON
            credentials (``{"clientId": ..., "secret": ...}``). Defaults to
            ``defaults.SECRET_ID_SFMC``.
        project_id: GCP project ID containing ``secret_id``. Defaults to
            ``defaults.GCP_PROJECT_ID``.

    Raises:
        ValueError: If ``cache_path`` is ``None`` or the SFMC secret payload
            is not valid JSON containing ``clientId`` and ``secret``.
        FileNotFoundError: If ``cache_path`` does not exist as a directory.
    """
    _log.info("Starting SFMC deployment sync for %s", deployment_name)
    year = utils.get_path_year(deployment_name)

    if sfmc_path is not None:
        _log.debug(
            "sfmc_path=%r was provided but is ignored; using an ephemeral "
            "temporary directory.",
            sfmc_path,
        )

    if cache_path is None:
        raise ValueError("cache_path must be provided.")
    target_cache_path = Path(cache_path).expanduser().resolve()
    if not target_cache_path.is_dir():
        _log.error("Cache path does not exist: %s", target_cache_path)
        raise FileNotFoundError(f"Cache path does not exist: {target_cache_path}")

    # 1. Determine glider name and retrieve SFMC API credentials
    glider = utils.get_glider_name(deployment_name)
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

    # 2. Stateless download into a temporary directory, then distribute
    with tempfile.TemporaryDirectory(prefix=f"sfmc-{deployment_name}-") as tmp_dir:
        sfmc_local_path = Path(tmp_dir)

        pipeline.download_from_sfmc(
            local_dir=sfmc_local_path,
            glider_name=glider,
            client_id=client_id,
            client_secret=client_secret,
        )

        # 3. Check for unexpected file extensions
        sfmc_file_ext = utils.find_extensions(sfmc_local_path)
        file_ext_expected = {
            ".cac",
            ".CAC",
            ".sbd",
            ".tbd",
            ".ad2",
            ".ccc",
            ".scd",
            ".tcd",
            ".cam",
        }
        file_ext_unk = sfmc_file_ext.difference(file_ext_expected)
        if file_ext_unk:
            _log.warning(
                "Files with the following unexpected extensions (%s) "
                "were downloaded from SFMC and will not be organized or uploaded.",
                ", ".join(file_ext_unk),
            )

        # 4. Cache file management (append-only copy into cache_path)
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

        # 5. Stage and sync binary files to GCS (append-only)
        bucket_stbd_prefix = (Path(year) / deployment_name / "binary/rt").as_posix()
        _stage_and_sync_to_gcs(
            file_extensions=sfmc_file_ext,
            ext_regex=r"\.[SsTt]bd$",
            subdir_name="stbd",
            local_path=sfmc_local_path,
            bucket_name=bucket_name,
            gcs_prefix=bucket_stbd_prefix,
            rsync_delete=False,
        )


def _stage_and_sync_to_gcs(
    file_extensions: set[str],
    ext_regex: str,
    subdir_name: str,
    local_path: str | Path,
    bucket_name: str,
    gcs_prefix: str,
    rsync_delete: bool = False,
) -> None:
    """Move matching files into a staging subdirectory and sync to GCS.

    Args:
        file_extensions: Set of all file extensions present in ``local_path``.
        ext_regex: Regular expression pattern matching target file extensions.
        subdir_name: Name of the staging subdirectory created under
            ``local_path``.
        local_path: Directory containing downloaded SFMC files.
        bucket_name: Target GCS bucket name.
        gcs_prefix: Target object prefix within the GCS bucket.
        rsync_delete: If ``True``, deletes unmatched files at the GCS
            destination. Defaults to ``False`` (append-only).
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
        