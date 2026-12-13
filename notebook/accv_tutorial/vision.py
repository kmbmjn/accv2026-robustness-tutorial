"""Shared Imagenette sample, ViT-Tiny checkpoints and batched inference."""

import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import timm
import torch
from PIL import Image
from torchvision.datasets import Imagenette

from . import ASSETS, DATA, SAMPLES

DEMO_SIZE = 500
CHECKPOINTS = {"DirectAdd": "Standard", "PreLayerNorm": "PreLayerNorm"}


def imagenette(split, transform, *, download=False):
    """Full dataset for the optional fine-tuning recipe, separate from the demo."""
    root = DATA
    return Imagenette(
        str(root),
        split=split,
        size="320px",
        transform=transform,
        download=download and not (root / "imagenette2-320").is_dir(),
    )


def sample_indices(size, count):
    """Use one evenly spaced reference set for both the full cache and the ZIP."""
    if size < DEMO_SIZE:
        raise ValueError(f"The demo needs {DEMO_SIZE} photos. Found {size}.")
    if not 1 <= count <= DEMO_SIZE:
        raise ValueError(f"Choose between 1 and {DEMO_SIZE} photos.")
    reference = torch.linspace(0, size - 1, DEMO_SIZE).long()
    return reference[torch.linspace(0, DEMO_SIZE - 1, count).long()].tolist()


def validation_sample(transform, count=DEMO_SIZE):
    """Read the same ordered JPEGs on every platform without unpacking a dataset."""
    with ZipFile(SAMPLES / "imagenette_val_500.zip") as bundle:
        classes = json.loads(bundle.read("classes.json"))
        files = [name for name in bundle.namelist() if name.lower().endswith(".jpeg")]
        images, labels, filenames = [], [], []
        for index in sample_indices(len(files), count):
            path = Path(files[index])
            with Image.open(BytesIO(bundle.read(files[index]))) as photo:
                images.append(transform(photo.convert("RGB")))
            labels.append(int(path.parent.name))
            filenames.append(path.name)
    return torch.stack(images), torch.tensor(labels), classes, filenames


def normalize(x):
    """Use the mean and standard deviation from ViT-Tiny training."""
    return (x - 0.5) / 0.5


def vit_tiny(*, pretrained=False):
    return timm.create_model(
        "vit_tiny_patch16_224.augreg_in21k_ft_in1k", pretrained=pretrained, num_classes=10
    )


def load_vit(name, device):
    """Build the matching patch layer, then load local weights in full precision."""
    path = ASSETS / f"m1_vit_tiny_{CHECKPOINTS[name]}.pt"
    model = vit_tiny()
    if name == "PreLayerNorm":
        model.patch_embed.norm = torch.nn.LayerNorm(model.embed_dim)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


@torch.no_grad()
def accuracy(model, x, y, batch_size=64):
    """Move only one batch to the accelerator at a time."""
    device = next(model.parameters()).device
    hits = 0
    for images, labels in zip(x.split(batch_size), y.split(batch_size)):
        scores = model(normalize(images.to(device)))
        hits += (scores.argmax(dim=1).cpu() == labels).sum().item()
    return hits / len(y)


@torch.no_grad()
def features(model, x, batch_size=64):
    """Return the features just before the classifier."""
    device = next(model.parameters()).device
    batches = []
    for batch in x.split(batch_size):
        tokens = model.forward_features(normalize(batch.to(device)))
        batches.append(model.forward_head(tokens, pre_logits=True).cpu())
    return torch.cat(batches)


@torch.no_grad()
def predict_labels(model, images, classes):
    """Decode the labels for the small strip of example images."""
    device = next(model.parameters()).device
    logits = model(normalize(torch.stack(images).to(device)))
    return [classes[index] for index in logits.argmax(dim=1).tolist()]
