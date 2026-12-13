# Beyond Benchmark Accuracy

<img align="right" width="28%" alt="ACCV 2026, Osaka, Japan" src="notebook/assets/figures/accv-2026.svg">

A hands-on tutorial on robust vision models  
Bum Jun Kim, The University of Tokyo  
ACCV 2026, Osaka, Japan

[Tutorial website](https://sites.google.com/view/accv2026-robustvision)

One photo shows a chain saw. A model recognizes it at first, then calls it a parachute when the contrast rises. The same mistake appears under strong noise. These two lessons trace the change from pixels to model features and check the result on 500 labeled photos.

## Lessons

Both lessons use $x' = ax + b$. Here $x$ is a pixel value measured relative to the photo’s mean gray level. M1 changes the contrast factor $a$. M2 changes the strength of the additive noise $b$.

| Lesson | What changes | Notebook | Handout |
| --- | --- | --- | --- |
| M1. How contrast changes a prediction | Vary $a$ with $b = 0$ and compare DirectAdd with PreLayerNorm. | [Notebook](notebook/M1_patch_embedding_scaling.ipynb) | [PDF](materials/render/M1_patch_embedding_scaling.pdf) |
| M2. How Gaussian noise affects accuracy | Set $a = 1$ and add Gaussian noise $b$ to each color channel of each pixel. | [Notebook](notebook/M2_gaussian_noise_and_architecture.ipynb) | [PDF](materials/render/M2_gaussian_noise_and_architecture.pdf) |

Both notebooks run independently and include their outputs. They use [500 validation photos](notebook/samples/imagenette_val_500.zip), two local ViT-Tiny checkpoints and a [table of ImageNet scores](notebook/assets/m2_timm_model_scores.csv). Neither lesson downloads a dataset or trains a model.

## Run on an Apple Silicon Mac

Start in the folder containing this README. The saved runs used native Apple Silicon Python 3.12 on an M4 Pro. The pinned PyTorch 2.13.0 needs Python 3.10 to 3.14 and macOS 14 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Open either lesson in the notebook folder and choose Run All Cells. The setup cell reports the selected device. PyTorch uses MPS on supported Macs and falls back to the CPU if no accelerator is available. After package installation, both lessons run offline.

## Run on Google Colab

1. Download [accv-demo.zip](https://github.com/kmbmjn/accv2026-robustness-tutorial/releases/latest/download/accv-demo.zip) (about 43 MB). You can also [prepare it yourself](#prepare-the-demo-zip).
2. In Colab, open either [lesson](#lessons) from GitHub or upload its `.ipynb` file.
3. Select a GPU runtime if available. A CPU runtime also works.
4. Upload the ZIP to the runtime’s **Files** panel. Keep the name `accv-demo.zip` and leave the file zipped.
5. Choose **Run all**. The setup cells unpack the files and install timm if it is missing.

Each new runtime needs a copy of the ZIP. For a live session, upload the bundle and run the setup cells before presenting. The first run may need network access to install timm.

## Prepare the demo ZIP

Download and extract the repository or clone it with Git. From the folder containing this README, run the following command. It uses only the Python standard library and the files in this checkout.

```sh
python3 notebook/prepare_demo.py
```

The script writes `notebook/data/accv-demo.zip` (about 43 MB). For [Google Colab](#run-on-google-colab), upload this file as is. The bundle contains the two notebooks, [Python helpers](notebook/accv_tutorial/), requirements, figures, checkpoints, score table and 500 photos. On a Mac, the extracted bundle also works as a standalone folder. Start Jupyter there and open either lesson alongside the requirements file.

The compact sample is part of the project. The full Imagenette cache and generated demo ZIP stay out of Git. The optional [sample builder](notebook/prepare_samples.py) reproduces the sample from a full, local Imagenette validation set in notebook/data/imagenette2-320/val. Running the lessons and building the demo ZIP both use the existing sample.

## Reading the results

M1 tests contrast around each photo's mean gray level. DirectAdd uses the checkpoint named Standard. PreLayerNorm normalizes each patch before adding position. Both use a 224-pixel validation crop. Only the display clips the high-contrast colors.

M2 draws an independent noise value for each color channel of each pixel. Increasing the standard deviation σ makes the noise stronger. The accuracy test clips noisy pixel values to the range from 0 to 1. The feature comparison skips clipping to preserve the noise variance.

The separate ImageNet study compares accuracy and rank across 1,174 models. A positive rank gain means that a model moved up the ranking, even if its accuracy fell.

The saved runs use PyTorch 2.13.0, torchvision 0.28.0 and timm 1.0.22, the versions pinned in requirements.txt. Small numerical differences can occur across MPS, CUDA and CPU. The text reports the default settings.

## Rebuild the PDFs

Save the executed notebooks first. The following command uses their stored outputs. It requires nbconvert 7, Pandoc and XeLaTeX with TeX Gyre Heros and DejaVu Sans Mono.

```sh
jupyter nbconvert --to pdf --no-prompt --LatexPreprocessor.style=lovelace \
  --template-file=notebook/export/handout.tex.j2 \
  --output-dir=materials/render notebook/M[12]_*.ipynb
```

## Papers and credits

- M1 draws on [Improved robustness of vision transformers via prelayernorm in patch embedding](https://doi.org/10.1016/j.patcog.2023.109659). Its diagram follows Figure 9.
- M1 also shows Figure 1 of [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) by Dosovitskiy et al. (ICLR 2021).
- M2 draws on [Unlocking Noise-Resistant Vision](https://proceedings.mlr.press/v306/kim26w.html) and the [ImageNet corruption scores](https://github.com/kmbmjn/gaussian_noise_robustness).
- The photos come from [Imagenette](https://github.com/fastai/imagenette). The opening grid uses n02102040_810.JPEG and n03000684_11511.JPEG. The examples use motion blur, Gaussian noise with seed 7, brightness at 45% and contrast at 2.5×.
- The ViT-Tiny implementation and pretrained model come from [timm](https://github.com/huggingface/pytorch-image-models).

## Code license

The [MIT License](LICENSE) covers only the original Python source files and the original code in the two notebooks. Tutorial text, saved outputs, PDFs, figures, datasets, model checkpoints and other third-party materials are outside its scope.

[Contact Bum Jun Kim](https://kmbmjn.notion.site/)
