"""Build the offline M1 and M2 bundle from the checkout. No dataset download."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from accv_tutorial import ASSETS, DATA, SAMPLES

NOTEBOOK = Path(__file__).resolve().parent
HELPERS = ("__init__", "vision", "plotting", "scaling", "noise")
ASSET_NAMES = (
    "m1_vit_tiny_Standard.pt",
    "m1_vit_tiny_PreLayerNorm.pt",
    "m2_timm_model_scores.csv",
    "figures/accv-2026.png",
    "figures/gaussian-robustness-figure-6.png",
    "figures/gaussian-theorem-3-1.png",
    "figures/imagenette-robustness-gallery.png",
    "figures/prelayernorm-figure-9.png",
    "figures/prelayernorm-theorem-2.png",
    "figures/vit-figure-1.png",
)
DEMO_README = """Beyond Benchmark Accuracy — ACCV 2026

In Jupyter, open either notebook in this folder and run all cells.
In Colab, open either notebook and upload accv-demo.zip to the Files panel
before running all cells.

The MIT License in LICENSE covers only the original Python source files
and the original code in the two notebooks. It excludes tutorial text,
saved outputs, figures, datasets, model checkpoints and third-party materials.
"""


def prepare_demo():
    DATA.mkdir(parents=True, exist_ok=True)
    output = DATA / "accv-demo.zip"
    files = [NOTEBOOK / "accv_tutorial" / f"{name}.py" for name in HELPERS]
    files.extend(ASSETS / name for name in ASSET_NAMES)
    files.append(SAMPLES / "imagenette_val_500.zip")
    files.extend(sorted(NOTEBOOK.glob("M[12]_*.ipynb")))
    with TemporaryDirectory(dir=DATA) as staging:
        archive = Path(staging) / output.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            bundle.writestr("README.txt", DEMO_README)
            for name in ("LICENSE", "requirements.txt"):
                bundle.write(NOTEBOOK.parent / name, name)
            for path in files:
                bundle.write(path, path.relative_to(NOTEBOOK).as_posix())
        archive.replace(output)
    print(f"Prepared {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    prepare_demo()
