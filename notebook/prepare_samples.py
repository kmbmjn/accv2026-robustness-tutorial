"""Optional rebuild of the small JPEG archive from the local Imagenette cache."""

import json
from pathlib import Path
from zipfile import ZipFile

from torchvision.datasets import ImageFolder, Imagenette

from accv_tutorial import DATA, SAMPLES
from accv_tutorial.vision import DEMO_SIZE, sample_indices


def pack_imagenette():
    root = DATA / "imagenette2-320" / "val"
    photos = ImageFolder(root, is_valid_file=lambda path: path.lower().endswith(".jpeg"))
    names = Imagenette(DATA, "val", "320px").classes
    SAMPLES.mkdir(exist_ok=True)
    with ZipFile(SAMPLES / "imagenette_val_500.zip", "w") as bundle:
        bundle.writestr("classes.json", json.dumps([entry[0] for entry in names]))
        for index in sample_indices(len(photos), DEMO_SIZE):
            path, label = photos.samples[index]
            bundle.write(path, f"{label}/{Path(path).name}")


if __name__ == "__main__":
    pack_imagenette()
