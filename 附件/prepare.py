"""Fetch the pinned upstream source and its public Iris data."""
from io import BytesIO
from pathlib import Path
import tarfile
from urllib.request import urlopen
import zipfile

COMMIT = "9c2ab939e225134237a023d21cf77d19d44262c6"
SOURCE = f"https://codeload.github.com/D-Diaa/FastLloyd/zip/{COMMIT}"
DATA = "https://zenodo.org/records/15530593/files/real_datasets.tar.xz?download=1"


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return BytesIO(response.read())


if __name__ == "__main__":
    workspace = Path("upstream").resolve()
    with zipfile.ZipFile(fetch(SOURCE)) as archive:
        archive.extractall(workspace)
    checkout = workspace / f"FastLloyd-{COMMIT}"
    output = checkout / "data" / "iris.txt"
    output.parent.mkdir(exist_ok=True)
    with tarfile.open(fileobj=fetch(DATA), mode="r:xz") as archive:
        with archive.extractfile("iris.txt") as iris:
            output.write_bytes(iris.read())
    print(checkout)
