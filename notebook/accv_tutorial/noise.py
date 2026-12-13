"""Corruptions, layer measurements and figures for M2."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from matplotlib.colors import LinearSegmentedColormap
from PIL import ImageDraw
from torchvision.transforms import functional as TF

from .plotting import BLUE, GRAY, INK

RUST = "#ad501c"
rank_colors = LinearSegmentedColormap.from_list("rank_gain", [RUST, "#b7bec4", BLUE])


def add_noise(x, sigma, generator):
    """Add Gaussian noise with standard deviation sigma, then clip to the valid range [0, 1]."""
    return (x + sigma * torch.randn(x.shape, generator=generator)).clamp(0, 1)


def show_noise_levels(sigmas, images, predictions, accuracies):
    _fig, axes = plt.subplots(
        1, len(sigmas), figsize=(1.5 * len(sigmas), 2.0), layout="compressed", squeeze=False
    )
    for ax, sigma, image, label, accuracy in zip(
        axes.flat, sigmas, images, predictions, accuracies
    ):
        ax.imshow(image.permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.set_title(f"σ = {sigma:g}\n{label}\nAccuracy {accuracy:.1%}")
        ax.set_axis_off()
    plt.show()


def weather_examples(photo, rng):
    height, width = photo.shape[-2:]
    # Mix the image with scattered light. A smooth opacity field creates patches of fog.
    opacity_grid = torch.tensor(rng.uniform(0.28, 0.82, (1, 1, 6, 6)), dtype=photo.dtype)
    opacity = F.interpolate(
        opacity_grid, size=(height, width), mode="bicubic", align_corners=False
    )[0].clamp(0, 0.9)
    fog = torch.lerp(photo, torch.full_like(photo, 0.96), opacity)

    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    distance_sq = (x - 0.22).square() + (y - 0.22).square()
    halo = (0.85 * torch.exp(-distance_sq / 0.06) + torch.exp(-distance_sq / 0.002)).clamp(max=1)
    sunlight = photo.new_tensor([1.0, 0.91, 0.68])[:, None, None]
    flare = torch.lerp(photo, sunlight, halo)

    rain_layer = TF.to_pil_image(photo)
    pen = ImageDraw.Draw(rain_layer)
    for px, py in rng.integers((0, 0), (width, height), size=(370, 2)).tolist():
        pen.line((px, py, px - 4, py + 13), fill=(190, 204, 215), width=1)
    rain = torch.lerp(photo, TF.to_tensor(rain_layer), 0.65)

    snow_layer = TF.to_pil_image(photo)
    pen = ImageDraw.Draw(snow_layer)
    for px, py in rng.integers((0, 0), (width, height), size=(630, 2)).tolist():
        radius = int(rng.choice([1, 1, 2]))
        pen.ellipse((px - radius, py - radius, px + radius, py + radius), fill="white")
    snow = torch.lerp(photo, TF.to_tensor(snow_layer), 0.82)
    return fog, rain, snow, flare


def corruption_views(photo, seed=7):
    height, width = photo.shape[-2:]
    generator = torch.Generator().manual_seed(seed)
    fog, rain, snow, flare = weather_examples(photo, np.random.default_rng(seed))
    impulse = torch.rand((1, height, width), generator=generator)
    salt_pepper = torch.where(impulse < 0.04, 0.0, torch.where(impulse > 0.96, 1.0, photo))
    # A horizontal exposure trail averages over a line of neighboring pixels.
    padded = F.pad(photo[None], (9, 9, 0, 0), mode="reflect")
    motion_blur = F.avg_pool2d(padded, kernel_size=(1, 19), stride=1)[0]
    bilinear = T.InterpolationMode.BILINEAR
    return {
        "Clean": photo,
        "Gaussian noise": add_noise(photo, 0.18, generator),
        "Shot noise": (torch.poisson(18 * photo, generator=generator) / 18).clamp(0, 1),
        "Salt and pepper": salt_pepper,
        "Motion blur": motion_blur,
        "Fog": fog,
        "Rain": rain,
        "Snow": snow,
        "Sun flare": flare,
        "Erasing": TF.erase(
            photo,
            height // 3,
            width // 3,
            height // 3,
            width // 3,
            photo.mean(dim=(1, 2), keepdim=True),
        ),
        "Brightness": TF.adjust_brightness(photo, 0.60),
        "Contrast": TF.adjust_contrast(photo, 0.45),
        "Hue": TF.adjust_hue(photo, 0.18),
        "Rotation": TF.rotate(photo, 20, interpolation=bilinear),
        "Shift / scale / rotate": TF.affine(
            photo,
            angle=-12,
            translate=[width // 7, height // 9],
            scale=0.82,
            shear=0,
            interpolation=bilinear,
        ),
    }


def show_corruptions(views, class_name):
    fig, axes = plt.subplots(3, 5, figsize=(8.1, 5.2), layout="compressed")
    for ax, (label, view) in zip(axes.flat, views.items()):
        ax.imshow(view.permute(1, 2, 0), interpolation="nearest")
        ax.set_title(label, fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"One Imagenette photo under 14 corruptions ({class_name})")
    plt.show()


def low_pass(noise, cutoff):
    """Keep only the spatial frequencies below the cutoff in cycles per pixel."""
    fy = torch.fft.fftfreq(noise.shape[-2]).view(-1, 1)
    fx = torch.fft.fftfreq(noise.shape[-1]).view(1, -1)
    keep = (fy**2 + fx**2).sqrt() <= cutoff
    # Batch the FFT to limit peak memory on laptops and Colab.
    return torch.cat(
        [
            torch.fft.ifft2(torch.fft.fft2(batch) * keep).real.contiguous()
            for batch in noise.split(32)
        ]
    )


def only(white, region):
    """Keep the noise in one region (an index into the image tensor) and set the rest to zero."""
    out = torch.zeros_like(white)
    out[region] = white[region]
    return out


def uniform(white, sigma):
    """Uniform noise with standard deviation sigma, made from the same random numbers."""
    return sigma * 3**0.5 * (2 * torch.special.ndtr(white / sigma) - 1)


def perturbations(white, sigma, cutoff):
    """Yield disturbances made from the same white noise and directional variance budget."""
    yield "GaussianNoise", white
    yield "UniformNoise", uniform(white, sigma)
    yield "SignNoise", sigma * white.sign()
    low = low_pass(white, cutoff)
    yield "HighFrequencyPart", white - low
    yield "LowFrequencyPart", low
    yield "GreenChannelOnly", only(white, (slice(None), 1))
    height, width = white.shape[-2:]
    center = (
        slice(None),
        slice(None),
        slice(height // 4, 3 * height // 4),
        slice(width // 4, 3 * width // 4),
    )
    yield "CenterRegionOnly", only(white, center)


def show_feature_change(results):
    """Compare average squared feature distances with the Gaussian baseline."""
    changes = results["Feature change"].iloc[::-1]
    labels = changes.index.str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)
    _fig, ax = plt.subplots(figsize=(7.3, 3.1), layout="constrained")
    colors = [BLUE if label == "GaussianNoise" else "#7596ad" for label in changes.index]
    bars = ax.barh(labels, changes, color=colors, height=0.62)
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
    ax.axvline(1, color=INK, linewidth=1, linestyle="--")
    ax.set(
        xlabel="Mean squared feature change (Gaussian noise = 1)",
        xlim=(0, max(1, changes.max()) * 1.14),
    )
    ax.grid(axis="y", visible=False)
    plt.show()


def energy_gain(step, x):
    """Mean square of the output of a step, divided by the mean square of its input."""
    return (step(x) ** 2).mean().item() / (x**2).mean().item()


def downsample(s):
    """A resize step that shrinks the image by the factor s."""
    return lambda x: F.interpolate(x, scale_factor=1 / s, mode="bicubic", antialias=True)


def show_filter_gains(picture, white, kernel_sizes, resize_factors):
    panels = (
        (
            "Box average",
            "Window width (pixels)",
            kernel_sizes,
            lambda k: lambda x: F.avg_pool2d(x, k),
            "Box rule",
        ),
        (
            "Bicubic resize with antialiasing",
            "Downsampling factor",
            resize_factors,
            downsample,
            "Box reference",
        ),
    )
    _fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.2), sharey=True, layout="constrained")
    for ax, (title, xlabel, sizes, make_step, reference) in zip(axes, panels):
        steps = [make_step(size) for size in sizes]
        ax.plot(
            sizes,
            [1 / size**2 for size in sizes],
            color="#c5cdd2",
            linewidth=7,
            label=reference + " (1 / size²)",
        )
        ax.plot(
            sizes,
            [energy_gain(step, picture) for step in steps],
            "o-",
            color=BLUE,
            markersize=4,
            label="Photo",
        )
        ax.plot(
            sizes,
            [energy_gain(step, white) for step in steps],
            "s--",
            color=INK,
            markersize=4,
            label="Noise",
        )
        ax.set(xscale="log", yscale="log", xlabel=xlabel, title=title)
        ax.set_xticks(sizes, [f"{size:g}" for size in sizes])
        ax.minorticks_off()
        ax.legend(loc="lower left", fontsize=8.5)
    axes[0].set_ylabel("Output energy / input energy")
    plt.show()


def show_step_gains(steps, white):
    print(f"{'Operation':<23}{'Predicted gain':>16}{'Measured gain':>16}{'Output mean':>15}")
    for name, (step, rule) in steps.items():
        predicted = "-" if rule is None else f"{rule:.2f}"
        mean = step(white).mean().item()
        print(
            f"{name:<23}{predicted:>16}{energy_gain(step, white):>16.2f}"
            f"{0 if abs(mean) < 0.005 else mean:>15.2f}"
        )


def show_model_ranks(scores, focus):
    """Highlight the two checkpoints from the accuracy table."""
    fig, ax = plt.subplots(figsize=(7.4, 3.85), layout="constrained")
    dots = ax.scatter(
        scores["clean"],
        scores["gaussian_noise"],
        c=scores["rank_gain"],
        s=11,
        cmap=rank_colors,
        vmin=-500,
        vmax=500,
    )
    fig.colorbar(dots, ax=ax, pad=0.025, extend="both", label="Rank gain under noise")
    for label, row in focus.iterrows():
        point = (row["clean"], row["gaussian_noise"])
        ax.scatter(*point, s=52, color=INK, edgecolor="white", zorder=4)
        ax.annotate(
            label,
            point,
            xytext=(-26, 13),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": INK},
        )
    ax.set(
        xlabel="Clean accuracy (%)",
        ylabel="Noisy accuracy (%)",
        title=f"{len(scores):,} pretrained ImageNet models",
    )
    plt.show()


def show_matched_vits(by_patch, by_resolution, vit_b16):
    """Compare signed rank gains, keeping the shared y-axis and a visible zero."""
    _fig, axes = plt.subplots(1, 3, figsize=(9, 3.35), sharey=True, layout="constrained")
    for ax, pairs, values, title in (
        (axes[0], by_patch, (16, 32), "Patch width"),
        (axes[1], by_resolution, (384, 224), "Input width"),
    ):
        left, right = values
        for pair in pairs[[left, right]].to_numpy():
            ax.plot([0, 1], pair, color=GRAY, linewidth=1.0, zorder=1)
        for i, (width, color) in enumerate(zip(values, [RUST, BLUE])):
            ax.scatter(np.full(len(pairs), i), pairs[width], color=color, s=30, zorder=2)
        ax.set_xticks([0, 1], [f"{width} px" for width in values])
        ax.set_title(f"{title} ({len(pairs)} pairs)")
    for position, (constant, color) in enumerate(((0.2613, RUST), (0.5, BLUE))):
        group = vit_b16[np.isclose(vit_b16["norm_std"], constant)]
        axes[2].scatter(np.full(len(group), position), group["rank_gain"], color=color, s=30)
    axes[2].set_xticks([0, 1], ["CLIP\n÷ 0.26", "Supervised\n÷ 0.5"])
    axes[2].set_title(f"ViT-Base ({len(vit_b16)} models)")
    axes[0].set_ylabel("Rank gain under Gaussian noise")
    for ax in axes:
        ax.set_xlim(-0.5, 1.5)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.grid(axis="x", visible=False)
    plt.show()
