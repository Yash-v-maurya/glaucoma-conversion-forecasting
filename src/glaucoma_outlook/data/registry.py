"""Registry of the public datasets used by the project.

Every downloadable file is pinned to an immutable URL (a git commit, a Hugging Face revision or
a figshare file id) and to a SHA-256 hash that was computed and checked on 17 Nov 2026.
Datasets are never committed to the repository; `outlook data fetch` downloads them.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class FileSpec(BaseModel):
    """One file of a dataset."""

    name: str = Field(description="file name inside data/raw/<dataset>/")
    url: str | None = Field(default=None, description="immutable download URL (None = manual)")
    sha256: str | None = Field(default=None, description="expected SHA-256, lowercase hex")
    size: int | None = Field(default=None, description="expected size in bytes (informational)")
    optional: bool = Field(default=False, description="only fetched with --include-optional")

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, v: str | None) -> str | None:
        if v is not None and not _SHA256.match(v):
            raise ValueError(f"not a lowercase SHA-256 hex digest: {v!r}")
        return v

    @field_validator("name")
    @classmethod
    def _check_name(cls, v: str) -> str:
        if "/" in v or "\\" in v or v in {"", ".", ".."}:
            raise ValueError(f"file name must be a plain name, got {v!r}")
        return v


class Dataset(BaseModel):
    """A public dataset with licence, citation and file list."""

    key: str
    title: str
    role: str
    licence: str
    licence_url: str
    citation: str
    homepage: str
    access: Literal["direct", "manual"]
    default: bool = Field(description="fetched by `outlook data fetch --all`")
    requires_licence_ack: bool = False
    manual_instructions: str | None = None
    notes: str = ""
    files: list[FileSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Dataset:
        if self.access == "direct":
            if not self.files:
                raise ValueError(f"{self.key}: a direct dataset needs files")
            for f in self.files:
                if not (f.url and f.url.startswith("https://") and f.sha256):
                    raise ValueError(
                        f"{self.key}/{f.name}: direct files need an https URL + sha256"
                    )
        elif not self.manual_instructions:
            raise ValueError(f"{self.key}: a manual dataset needs manual_instructions")
        names = [f.name for f in self.files]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.key}: duplicate file names")
        return self

    def required_files(self, include_optional: bool = False) -> list[FileSpec]:
        return [f for f in self.files if include_optional or not f.optional]


# --------------------------------------------------------------------------------------------
_UW_COMMIT = "0c07384b1345aca702f503a959d8815ff0bfa17a"  # uw-biomedical-ml/uwhvf master, 2022-01-03
_UW = f"https://raw.githubusercontent.com/uw-biomedical-ml/uwhvf/{_UW_COMMIT}"

_HF_REV = "7a5b7ca96d163a82e1e05c7e0995146c5015856c"  # harvardairobotics/Harvard-GDP
_HF = f"https://huggingface.co/datasets/harvardairobotics/Harvard-GDP/resolve/{_HF_REV}"

UWHVF = Dataset(
    key="uwhvf",
    title="UWHVF: University of Washington Humphrey Visual Fields",
    role="training + internal cross-validation (HFA 24-2, longitudinal)",
    licence="BSD-3-Clause",
    licence_url="https://github.com/uw-biomedical-ml/uwhvf/blob/master/LICENSE",
    citation=(
        "Giovanni Montesano, Andrew Chen, Randy Lu, Cecilia S. Lee, Aaron Y. Lee; UWHVF: A "
        "Real-World, Open Source Dataset of Perimetry Tests From the Humphrey Field Analyzer at "
        "the University of Washington. Trans. Vis. Sci. Tech. 2022;11(1):2. "
        "(citation as given in the dataset README)"
    ),
    homepage="https://github.com/uw-biomedical-ml/uwhvf",
    access="direct",
    default=True,
    notes=(
        "28,943 tests / 3,871 patients / 7,428 eyes, 1998-2018, IRB-approved, de-identified. "
        "Clinic cohort (everyone was referred for perimetry); no diagnosis labels."
    ),
    files=[
        FileSpec(
            name="VF_Data.csv",
            url=f"{_UW}/CSV/VF_Data.csv",
            size=33735723,
            sha256="5b6999ca0ca229a93b1aacc44bbac7f68eb28962ace0aa9ef31e7fca28fb6b0e",
        ),
        FileSpec(
            name="Coord_242.csv",
            url=f"{_UW}/CSV/Coord_242.csv",
            size=600,
            sha256="33a53a4383fd44367d9a840a3e3b48a27770be25c40aebfabe02dab0aff5b467",
        ),
        FileSpec(
            name="LICENSE",
            url=f"{_UW}/LICENSE",
            size=1524,
            sha256="953113deef0b0fc10c89cf224e0743596677f5ff4c0a03b84ff12802ddab9d16",
        ),
        FileSpec(
            name="datasheet.md",
            url=f"{_UW}/datasheet.md",
            size=8602,
            sha256="5e19f0b42c10449059edbd0d2b29258675c28a558dcb0b476ea6f0f6657f6f6f",
        ),
    ],
)

GRAPE = Dataset(
    key="grape",
    title="GRAPE: multi-modal longitudinal glaucoma dataset (Zhejiang University)",
    role="exploratory cross-device check only (Octopus perimeter, 61-point G1 grid)",
    licence="CC0-1.0",
    licence_url="https://creativecommons.org/publicdomain/zero/1.0/",
    citation=(
        "Huang X, Kong X, Shen Z, Ouyang J, Li Y, Jin K, Ye J. GRAPE: A multi-modal dataset of "
        "longitudinal follow-up visual field and fundus images for glaucoma management. "
        "Scientific Data (2023). doi:10.1038/s41597-023-02424-4"
    ),
    homepage="https://doi.org/10.6084/m9.figshare.c.6406319.v1",
    access="direct",
    default=True,
    notes="263 eyes / 144 glaucoma patients, 2015-2022. Only the VF + clinical sheet is fetched.",
    files=[
        FileSpec(
            name="VF_and_clinical_information.xlsx",
            url="https://ndownloader.figshare.com/files/41670009",
            size=444929,
            sha256="40dcce24b54974373a60950c45cff0b530c37d2655befe36a92103b8ecbd32ae",
        ),
    ],
)

HARVARD_GDP = Dataset(
    key="harvard_gdp",
    title="Harvard-GDP: Harvard Glaucoma Detection and Progression",
    role="optional M12: structure (OCT RNFLT) + progression labels",
    licence="CC-BY-NC-ND-4.0 (non-commercial; must not be used for clinical decisions)",
    licence_url="https://creativecommons.org/licenses/by-nc-nd/4.0/",
    citation=(
        "Luo Y, Shi M, Tian Y, Elze T, Wang M. Harvard Glaucoma Detection and Progression: A "
        "Multimodal Multitask Dataset and Generalization-Reinforced Semi-Supervised Learning. "
        "ICCV 2023, pp. 20471-20482."
    ),
    homepage="https://huggingface.co/datasets/harvardairobotics/Harvard-GDP",
    access="direct",
    default=False,
    requires_licence_ack=True,
    notes="1,000 patients. data_summary.csv holds demographics, labels, MD and 52 TD values.",
    files=[
        FileSpec(
            name="data_summary.csv",
            url=f"{_HF}/ReadMe/data_summary.csv",
            size=212619,
            sha256="24fb5c587ffac23d5645b2542352102d4d49f21f457e0832afa215574e1e9f24",
        ),
        FileSpec(
            name="data_description.txt",
            url=f"{_HF}/ReadMe/data_description.txt",
            size=668,
            sha256="cb55649b37b2ebb2c4adb8cc9b941e47c750edfe90109ecb1eeeca30eea18171",
        ),
        FileSpec(
            name="DATASET_CARD.md",
            url=f"{_HF}/README.md",
            size=4396,
            sha256="d8fd05faa157bf6978531e84e688a1e18c13ce65d55417bf57b53810bad1dcb7",
        ),
        FileSpec(
            name="dataset.zip",
            url=f"{_HF}/Dataset/dataset.zip",
            size=9536673585,
            optional=True,
            sha256="b66eceaa444409fc6d4118a03ca9887642d583ca651f253ebd63933f96435ee3",
        ),
    ],
)

# The official site (rodrep.com) is unreachable: broken TLS chain plus a bot gate that never
# completes. The original release files (Patients / VisualFields / VFPoints) are redistributed
# unchanged with the peer-reviewed simulator of Li et al. 2023 (TVST 12(6):27), pinned here.
_RT_COMMIT = "604e5571e34b78eb8f986fe125d7805729e2cecd"  # 2025-01-22
_RT = (
    "https://raw.githubusercontent.com/lcapacitor/glaucomatous-longitudinal-vf-simulator/"
    f"{_RT_COMMIT}/data/Rotterdam"
)

ROTTERDAM = Dataset(
    key="rotterdam",
    title="Rotterdam Longitudinal Glaucomatous Visual Fields (RODREP)",
    role="external validation (same device: Humphrey 24-2 Full Threshold, ~10 yr, with IOP)",
    licence=(
        "Research use only. The original RODREP terms are unreachable (site offline); the files "
        "are redistributed in Li et al.'s MIT-licensed repository"
    ),
    licence_url="https://github.com/lcapacitor/glaucomatous-longitudinal-vf-simulator",
    citation=(
        "Bryan SR, Vermeer KA, Eilers PH, Lemij HG, Lesaffre EM. Robust and censored modeling and "
        "prediction of progression in glaucomatous visual fields. Invest Ophthalmol Vis Sci. "
        "2013;54(10):6694-6700. Mirror: Li Y et al. A Data-Driven Model for Simulating "
        "Longitudinal Visual Field Tests in Glaucoma. Transl Vis Sci Technol. 2023;12(6):27."
    ),
    homepage="http://www.rodrep.com/longitudinal-glaucomatous-vf-data---description.html",
    access="direct",
    default=False,
    requires_licence_ack=True,  # original terms cannot be re-read, so ask explicitly
    notes=(
        "139 patients, both eyes, 4,863 tests x 54 points (THRESHOLD + TOTAL_DEVIATION). "
        "AGE is in days; IOP = -1 means missing."
    ),
    files=[
        FileSpec(
            name="Patients.csv",
            url=f"{_RT}/Patients.csv",
            size=1021,
            sha256="496e34e180c32d5cde544bf9a9ff3e183ee4c630a4b802b598e609539d6d92fa",
        ),
        FileSpec(
            name="VisualFields.csv",
            url=f"{_RT}/VisualFields.csv",
            size=136751,
            sha256="67c06b6449f450a8f12b61437965750517bf6b93794c6af7767f13da4697bd91",
        ),
        FileSpec(
            name="VFPoints.csv",
            url=f"{_RT}/VFPoints.csv",
            size=4352572,
            sha256="f8d295fbe49ca59976ff22c9c29bc849ae09ecba55893049d38c23c00065e5d0",
        ),
    ],
)

REGISTRY: dict[str, Dataset] = {d.key: d for d in (UWHVF, GRAPE, HARVARD_GDP, ROTTERDAM)}


def get_dataset(key: str) -> Dataset:
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown dataset {key!r}; known: {', '.join(REGISTRY)}") from None
