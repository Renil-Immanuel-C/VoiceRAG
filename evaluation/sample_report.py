"""The evaluation corpus includes a real public report that is NOT stored in this repository.

Source (UK Government, Dstl): "Machine Learning with Limited Data", original version.
    Publication page: https://www.gov.uk/government/publications/machine-learning-with-limited-data
    Crown copyright 2020, Dstl. Published under the Open Government Licence v3.0
    (except where otherwise stated inside the document).

The question set in dataset.json refers to page numbers of this exact file, so the download is
verified against a SHA-256 hash and nothing else is accepted as a substitute.

Usage:  python evaluation/sample_report.py        # downloads docs/sample.pdf and verifies it
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://assets.publishing.service.gov.uk/media/5fcdf575d3bf7f5d06b02b0d/"
    "Machine_Learning_with_Limited_Data_original_version_.pdf"
)
SHA256 = "0fe2be429dca43fbd0e212ce5e6c6ffdf5169a506a9fb18573b680cec72f7176"
PATH = Path(__file__).resolve().parents[1] / "docs" / "sample.pdf"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_valid(path: Path = PATH) -> bool:
    return path.is_file() and _digest(path.read_bytes()) == SHA256


def require(path: Path = PATH) -> None:
    """Stop with a clear message unless the exact report is in place."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}.\nDownload the original report with:  python evaluation/sample_report.py")
    if not is_valid(path):
        raise SystemExit(
            f"{path} is not the expected file (SHA-256 mismatch), so the dataset's page numbers would not apply.\n"
            "Replace it with the original report:  python evaluation/sample_report.py"
        )


def download(path: Path = PATH) -> None:
    request = urllib.request.Request(URL, headers={"User-Agent": "voicerag-evaluation"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if _digest(data) != SHA256:
        raise SystemExit("Downloaded file does not match the expected SHA-256. Nothing was saved.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


if __name__ == "__main__":
    if is_valid():
        print(f"{PATH} is already in place and verified.")
    else:
        print(f"Downloading from {URL}")
        download()
        print(f"Saved and verified: {PATH}")
    sys.exit(0)
