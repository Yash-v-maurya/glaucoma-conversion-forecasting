"""M1: data acquisition: public datasets, pinned URLs, SHA-256 verification, provenance."""

from glaucoma_outlook.data.acquire import (
    DataError,
    FileStatus,
    LicenceNotAccepted,
    dataset_dir,
    fetch,
    register_manual,
    verify,
)
from glaucoma_outlook.data.registry import REGISTRY, Dataset, FileSpec, get_dataset

__all__ = [
    "REGISTRY",
    "DataError",
    "Dataset",
    "FileSpec",
    "FileStatus",
    "LicenceNotAccepted",
    "dataset_dir",
    "fetch",
    "get_dataset",
    "register_manual",
    "verify",
]
