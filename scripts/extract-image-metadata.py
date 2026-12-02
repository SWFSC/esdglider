"""Extract deployment JSON and image JSONL metadata using shared YAML settings.

Reads images in the imagery bucket at {year}/{deployment}/images/. Writes
metadata beneath {year}/{deployment}/ in the metadata bucket. Cloud Storage
object APIs are used directly; no bucket mounts are required. Logs go to
stderr, not the logs bucket. --dry-run prints paths without cloud access.
Existing outputs require --overwrite. Extraction is staged locally before
publication; failed publication may leave partial outputs requiring inspection.
"""

from __future__ import annotations

import io
import json
import logging
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from tqdm import tqdm

from esdglider import imagery_cli

if TYPE_CHECKING:
    from google.cloud.storage.blob import Blob

logger = logging.getLogger(__name__)
IMAGE_READ_CHUNK_SIZE = 256 * 1024


def _extract_blob_metadata(blob: Blob) -> dict:
    """Extract one image's metadata through a chunked GCS object reader.

    Args:
        blob: Cloud Storage image object.

    Returns:
        Per-image metadata in the existing JSONL shape.
    """
    from esdglider import imagery

    image_path = PurePosixPath(blob.name)
    with (
        blob.open("rb", chunk_size=IMAGE_READ_CHUNK_SIZE) as reader,
        io.BufferedReader(reader) as image_file,
    ):
        return imagery.extract_image_metadata_from_stream(
            image_file, image_path.name, image_path.parent.name,
        )


def run_pipeline(
    image_blobs: list[Blob],
    deployment_name: str,
    deployment_blob: Blob,
    image_metadata_blob: Blob,
    num_cores: int | None = None,
    *,
    overwrite: bool = False,
) -> None:
    """Extract metadata locally, then publish the two completed GCS objects.

    Args:
        image_blobs: Nonempty image objects, in deterministic order
                     for reproducibility (consistent jsonl outputs).
        deployment_name: Deployment identifier.
        deployment_blob: Deployment JSON destination.
        image_metadata_blob: Image JSONL destination.
        num_cores: Positive worker count, or None for the executor default.
        overwrite: Whether existing outputs may be replaced.

    Raises:
        ValueError: If images or the worker count are invalid.
        OSError: If local staging fails.
        FileExistsError: If an output exists without overwrite permission.
    """
    if not image_blobs:
        raise ValueError("No image files found.")
    if num_cores is not None and (type(num_cores) is not int or num_cores < 1):
        raise ValueError("num_cores must be a positive integer.")
    output_blobs = (deployment_blob, image_metadata_blob)
    if not overwrite:
        for blob in output_blobs:
            if blob.exists():
                raise FileExistsError(
                    f"{blob.name} exists; inspect it or use --overwrite."
                )
    from esdglider import imagery

    with tempfile.TemporaryDirectory(prefix="image-metadata-") as directory:
        deployment_output = Path(directory) / "deployment.json"
        image_output = Path(directory) / "images.jsonl"
        first_image = image_blobs[0]
        logger.info("Extracting deployment metadata from %s", first_image.name)
        with (
            first_image.open("rb", chunk_size=IMAGE_READ_CHUNK_SIZE) as reader,
            io.BufferedReader(reader) as image_file,
        ):
            metadata = imagery.extract_deployment_metadata_from_stream(
                image_file, deployment_name, first_image.name,
            )
        with deployment_output.open("w") as stream:
            json.dump(metadata, stream, indent=4)
        logger.info("Deployment metadata extracted and staged locally at %s", deployment_output)
        total_images = len(image_blobs)
        logger.info("Extracting per-image metadata for %d images. This may take a while", total_images)
        interactive = sys.stderr.isatty()
        with (
            image_output.open("w", encoding="utf-8") as stream,
            ThreadPoolExecutor(max_workers=num_cores) as executor,
            tqdm(
                total=total_images, desc="Image metadata", unit="image",
                file=sys.stderr, disable=not interactive,
            ) as progress,
        ):
            progress_interval = (total_images + 9) // 10
            for completed, result in enumerate(
                executor.map(_extract_blob_metadata, image_blobs), start=1,
            ):
                stream.write(json.dumps(result) + "\n")
                progress.update(1)
                if not interactive and (
                    completed % progress_interval == 0
                    or completed == total_images
                ):
                    logger.info(
                        "Processed image metadata for %d/%d images (%.0f%%)",
                        completed, total_images, completed * 100 / total_images,
                    )
        logger.info("Metadata staged locally; uploading outputs")
        for output, blob in zip(
            (deployment_output, image_output), output_blobs,
        ):
            logger.info("Uploading metadata object %s", blob.name)
            if overwrite:
                blob.upload_from_filename(str(output))
            else:
                blob.upload_from_filename(
                    str(output), if_generation_match=0,
                )
            logger.info("Uploaded metadata object %s", blob.name)


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and run metadata extraction.

    Args:
        argv: Optional arguments; defaults to the process command line.

    Raises:
        ValueError: If configuration or discovered input files are invalid.
        OSError: If local staging or metadata access fails.
    """
    parser = imagery_cli.create_parser("metadata", __doc__)
    args = parser.parse_args(argv)
    config = imagery_cli.load_config(args)
    imagery_cli.configure_logging()
    source_prefix = f"{config.year}/{config.deployment_name}/images/"
    deployment_metadata_name = (
        f"{config.year}/{config.deployment_name}/"
        f"{config.deployment_name}-deployment-metadata.json"
    )
    image_metadata_name = (
        f"{config.year}/{config.deployment_name}/"
        f"{config.deployment_name}-image-metadata.jsonl"
    )
    if args.dry_run:
        print(json.dumps({
            "imagedir": f"gs://{config.imagery_bucket}/{source_prefix}",
            "deplmetapath": (
                f"gs://{config.metadata_bucket}/{deployment_metadata_name}"
            ),
            "imgmetapath": (
                f"gs://{config.metadata_bucket}/{image_metadata_name}"
            ),
        }, indent=2))
        return

    # import only if it isn't a dry run (avoid unnecessary import)
    from google.cloud import storage
    from esdglider import utils # pretty heavy bc it uses numpy, pandas, xaray...

    client = storage.Client()
    image_bucket = client.bucket(config.imagery_bucket)
    metadata_bucket = client.bucket(config.metadata_bucket)
    image_blobs = sorted(
        (
            blob for blob in image_bucket.list_blobs(prefix=source_prefix)
            if PurePosixPath(blob.name).suffix.lower()
            in {".jpg", ".jpeg", ".png"}
        ),
        key=lambda blob: blob.name,
    )
    logger.info("Found %d supported image files", len(image_blobs))

    if not image_blobs:
        raise ValueError(
            f"No images found in gs://{config.imagery_bucket}/{source_prefix}."
        )
    for blob in image_blobs:
        if "checkpoint" in blob.name:
            logger.warning(
                "Questionable image path containing checkpoint: %s", blob.name,
            )
    utils.check_string_length([
        PurePosixPath(blob.name).name for blob in image_blobs
    ])
    run_pipeline(
        image_blobs, config.deployment_name,
        metadata_bucket.blob(deployment_metadata_name),
        metadata_bucket.blob(image_metadata_name),
        config.num_cores, overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
