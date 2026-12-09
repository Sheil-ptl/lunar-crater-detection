"""Fetch raw datasets into <CRATERS_DATA_DIR>/raw/ and verify their checksums."""

import hashlib
import logging
import ssl
import urllib.request
from pathlib import Path

import certifi

from craters.config import get_data_dir

logger = logging.getLogger(__name__)

# Every dataset the project uses, with the SHA-256 of the exact file we built
# against. If the provider ever changes the file, the checksum check fails
# loudly instead of results silently shifting between machines.
DATASETS = {
    "robbins": {
        "url": (
            "https://astrogeology.usgs.gov/ckan/dataset/f89f5478-b69a-486c-b9b5-30d7b0c5ad2b"
            "/resource/c4f25cc2-4f8a-4207-a845-5e176da3ac5a/download/"
            "lunar_crater_database_robbins_2018"
        ),
        "subdir": "robbins",
        "filename": "lunar_crater_database_robbins_2018.zip",
        "sha256": "694137e141138892555d0f976446875331d3317ea506ddf055d91b917ca307ab",
    },
    # LROC WAC global morphologic mosaic, 100 m/px, equirectangular. ~6 GB.
    "wac": {
        "url": (
            "https://planetarymaps.usgs.gov/mosaic/"
            "Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
        ),
        "subdir": "wac",
        "filename": "Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif",
        "sha256": "87159ead1888ae31bb647e957ec60943022b707ec804cb5353a304575936fd55",
    },
    # LROC mare boundary polygons (Nelson et al. 2014), lon -180..180, ±65° lat. 8.75 MB.
    # Used to check each split has maria, and for maria vs highlands scores.
    "mare": {
        "url": (
            "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/EXTRAS/"
            "SHAPEFILE/LROC_GLOBAL_MARE/LROC_GLOBAL_MARE_180.ZIP"
        ),
        "subdir": "mare",
        "filename": "LROC_GLOBAL_MARE_180.ZIP",
        "sha256": "a85073f6fe05a0b9b38db6cb1d2f667e51c134517debcd1f3b40fda9a58cde88",
    },
}

_PROGRESS_STEP = 0.05  # log every 5% so a multi-GB download shows it's still alive

_CHUNK_BYTES = 1024 * 1024  # read 1 MB at a time so large files never sit fully in memory

# USGS servers answer 403 Forbidden to Python's default client name ("Python-urllib/3.x"),
# so every request identifies itself with this project name instead.
_USER_AGENT = "lunar-crater-detection-downloader/0.1"

# Check HTTPS certificates against certifi's up-to-date bundle rather than the
# machine's own store: an outdated root in the desktop's Windows store made the
# LROC server's valid certificate look "expired". Same result on every machine.
_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def dataset_path(name: str) -> Path:
    """Where a dataset's raw file lives (or will live) on this machine."""
    info = DATASETS[name]
    return get_data_dir() / "raw" / info["subdir"] / info["filename"]


def sha256_of(path: Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str) -> Path:
    """Download one dataset if it's missing, then verify its checksum.

    Returns the path to the verified file. Raises ValueError on a checksum mismatch.
    """
    info = DATASETS[name]
    path = dataset_path(name)

    if path.exists():
        logger.info("%s already downloaded at %s", name, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Download to a temporary name first: if the connection drops halfway,
        # a half-written file never sits at the real path looking finished.
        partial = path.with_name(path.name + ".part")
        logger.info("Downloading %s from %s", name, info["url"])
        request = urllib.request.Request(info["url"], headers={"User-Agent": _USER_AGENT})
        with (
            urllib.request.urlopen(request, context=_SSL_CONTEXT) as response,
            partial.open("wb") as f,
        ):
            total_bytes = int(response.headers.get("Content-Length", 0))
            done_bytes, next_report = 0, _PROGRESS_STEP
            while chunk := response.read(_CHUNK_BYTES):
                f.write(chunk)
                done_bytes += len(chunk)
                if total_bytes and done_bytes / total_bytes >= next_report:
                    logger.info(
                        "  %s: %.0f%% of %.1f GB", name, 100 * next_report, total_bytes / 1e9
                    )
                    next_report += _PROGRESS_STEP
        partial.replace(path)
        logger.info("Saved %s (%.1f MB)", path, path.stat().st_size / 1e6)

    actual = sha256_of(path)
    if actual != info["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {info['sha256']}, got {actual}. "
            "Delete the file and download again; if it still fails, the source file changed."
        )
    logger.info("%s checksum OK", name)
    return path
