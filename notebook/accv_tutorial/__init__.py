"""Python helpers for the ACCV robust vision notebooks."""

import os
from pathlib import Path

_NOTEBOOK = Path(__file__).resolve().parent.parent
ASSETS = _NOTEBOOK / "assets"
DATA = _NOTEBOOK / "data"
SAMPLES = _NOTEBOOK / "samples"


def select_device():
    """Use the Colab GPU, Apple GPU or CPU, in that order."""
    # PyTorch reads this flag on import. Unsupported MPS operations can use the CPU.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_vit_notebook():
    """Set up the device and inline figures for the two Imagenette notebooks."""
    import sys
    from importlib.util import find_spec

    if "google.colab" in sys.modules and find_spec("timm") is None:
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm==1.0.22"],
                       check=True)
    device = select_device()
    import timm
    import torch

    from .plotting import configure_plots

    torch.set_num_threads(min(4, torch.get_num_threads()))
    configure_plots(image_format="retina")
    print(f"Device = {device}   PyTorch {torch.__version__}   timm {timm.__version__}")
    return device
