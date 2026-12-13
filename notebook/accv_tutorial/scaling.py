"""Fine-tuning and figures for the contrast-gain experiment in M1."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from . import ASSETS, vision

training_crop = T.RandomResizedCrop(
    224, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC
)


def fine_tune(model, name, device, *, epochs, learning_rate, batch_size=64):
    """Fine-tune on Imagenette and save the half-precision checkpoint."""
    augment = T.Compose([training_crop, T.RandomHorizontalFlip(), T.ToTensor()])
    loader = torch.utils.data.DataLoader(
        vision.imagenette("train", augment, download=True),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=epochs * len(loader), pct_start=0.1
    )
    model.to(device).train()
    for epoch in range(epochs):
        for step, (x, y) in enumerate(loader):
            loss = F.cross_entropy(model(vision.normalize(x.to(device))), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            if step % 50 == 0:
                print(f"  epoch {epoch + 1}, step {step}/{len(loader)}, loss {loss.item():.3f}")
    ASSETS.mkdir(parents=True, exist_ok=True)
    weights = {key: value.half().cpu() for key, value in model.state_dict().items()}
    torch.save(weights, ASSETS / f"m1_vit_tiny_{vision.CHECKPOINTS[name]}.pt")


def show_contrast_strip(images, factors, label):
    """Clip for the screen only. The classifier receives the original tensors."""
    fig, axes = plt.subplots(1, len(factors), figsize=(9, 2.1), layout="compressed", squeeze=False)
    for ax, factor, image in zip(axes.flat, factors, images):
        ax.imshow(image.clamp(0, 1).permute(1, 2, 0), interpolation="nearest")
        ax.set_title(f"{factor:g}×")
        ax.set_axis_off()
    fig.suptitle(f"Same {label}, increasing contrast")
    plt.show()


def show_pixel_histograms(photo, mean_gray, with_contrast, factor=2):
    """Compare brightness and contrast on one photo, clipping only for display."""
    edges = np.arange(0, 257, 8) - 0.5

    def histogram(image):
        values = (255 * image.clamp(0, 1)).round().cpu().numpy()
        return 100 * np.histogram(values, edges)[0] / values.size

    center = 255 * mean_gray(photo).item()
    original = histogram(photo)
    brighter = histogram(factor * photo)
    contrasted = histogram(with_contrast(photo, factor))
    top = 1.3 * max(original.max(), brighter.max(), contrasted.max())
    panels = [
        ("Brightness", brighter, 0, "#216eaf", "Values move toward white"),
        ("Contrast", contrasted, center, "#ad501c", "Values spread away from the mean"),
    ]
    _fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.55), sharey=True, layout="constrained", gridspec_kw={"wspace": 0.09}
    )
    axes[0].locator_params(axis="y", nbins=4)
    for ax, (name, values, pivot, color, title) in zip(axes, panels):
        ax.stairs(original, edges, fill=True, color="#d3d9de", label="Original")
        ax.stairs(values, edges, fill=True, color=color, alpha=0.18)
        ax.stairs(values, edges, color=color, lw=1.5, label=f"{name} ×{factor:g}")
        ax.set(xlim=(-0.5, 255.5), ylim=(0, top), xticks=[0, 64, 128, 192, 255],
               xlabel="Pixel value")
        ax.set_title(title, pad=26)
        ax.grid(False, axis="x")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, fontsize=10)
        ax.imshow(np.arange(256)[None], cmap="gray", aspect="auto",
                  extent=(-0.5, 255.5, -0.032 * top, 0), clip_on=False, zorder=4)
        ax.tick_params(axis="x", pad=7)

        # Follow the same dark and light channel values through both transformations.
        for start in (48, 120):
            end = np.clip(pivot + factor * (start - pivot), 0, 255)
            y = 0.855 * top
            ax.annotate("", (end, y), (start, y),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color))
            ax.plot(start, y, "o", ms=3.6, color=color)
            for value in (start, end):
                ax.text(value, 0.9 * top, f"{value:.0f}", ha="center", color=color, fontsize=9)
    axes[0].set_ylabel("Share of RGB values (%)")
    axes[1].axvline(center, ls="--", color="#55616b", lw=1)
    axes[1].text(center + 5, 0.615 * top, f"Mean gray level = {center:.1f}", fontsize=9)
    plt.show()


def show_accuracy(accuracy):
    """Use a doubling scale so the five contrast levels have equal spacing."""
    _fig, ax = plt.subplots(figsize=(7.5, 2.85), layout="constrained")
    styles = {"DirectAdd": ("#216eaf", "o", "--"), "PreLayerNorm": ("#ad501c", "s", "-")}
    for name, (color, marker, line) in styles.items():
        values = accuracy[name]
        ax.plot(
            values.index,
            values,
            color=color,
            marker=marker,
            linestyle=line,
            markerfacecolor="white",
            markeredgewidth=1.6,
            label=name,
        )
        ax.annotate(
            f"{values.iloc[-1]:.1f}%",
            (values.index[-1], values.iloc[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(accuracy.index, [f"{factor:g}×" for factor in accuracy.index])
    ax.set(
        xlabel="Contrast factor",
        ylabel="Accuracy (%)",
        ylim=(0, 104),
        yticks=[0, 25, 50, 75, 100],
        xlim=(0.9, accuracy.index.max() * 1.5),
    )
    ax.grid(False, axis="x")
    ax.legend(loc="center left")
    plt.show()
