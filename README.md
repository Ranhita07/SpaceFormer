# SpaceFormer: an illumination-aware Vision Transformer for space-object classification

Space imagery is hard on vision models: a satellite can be blinding in direct sunlight and almost invisible a few seconds later, and the same object can appear at very different sizes. **SpaceFormer** is a small experiment in changing a standard Vision Transformer (ViT) to handle both problems, then testing whether it beats ResNet-50, EfficientNet-B0 and a plain ViT.

**Short answer from this run: it did not.** SpaceFormer scored 98.7%, while ResNet-50 and plain ViT scored 100%. The test data turned out to be too easy to tell the models apart. The details are below, including what that means and what comes next.

> Course project: Soft Computing, VIT Chennai (April 2026). Everything is in one notebook: `softcomputing_1_.ipynb`.

---

## What the notebook does

1. **Generates a synthetic dataset** (no download needed) of 224×224 images with a black star-field background and three classes:
   - `satellite`: a rectangular body with two solar panels and an antenna
   - `debris`: an irregular dark polygon
   - `background`: stars only, sometimes with a faint planet edge
2. **Builds SpaceFormer** from a pretrained ViT-B/16 (`timm`, `vit_base_patch16_224`).
3. **Trains four models with the same recipe**: SpaceFormer, plain ViT, ResNet-50, EfficientNet-B0.
4. **Compares** accuracy and macro F1 on the validation set.

## Dataset

| | |
|---|---|
| Source | Generated in the notebook with PIL and NumPy |
| Classes | 3 (`background`, `debris`, `satellite`) |
| Size | 1,500 images: 500 per class |
| Split | 1,200 train / 300 validation (400 / 100 per class) |
| Image size | 224×224 |

## The model

SpaceFormer keeps the pretrained ViT transformer blocks and swaps out two parts:

- **Illumination-aware patch embedding.** Each image patch is projected twice, once by a "bright" path and once by a "dark" path. A small learned gate (a sigmoid over the patch) decides how much of each to mix: `out = gate × bright + (1 − gate) × dark`.
- **Scale-aware positional bias.** A learned positional embedding plus one of four learned "scale" vectors added to every token.
- **New classifier head:** Linear (768→256) → GELU → Dropout (0.3) → Linear (256→3).

Total parameters: **86,592,260**.

## Training setup (identical for all four models)

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 3e-4, weight decay 0.05 |
| Schedule | Cosine annealing over 5 epochs |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size | 32 |
| Gradient clipping | 1.0 |
| Augmentation (train only) | Horizontal flip, rotation ±20°, color jitter (brightness 0.4, contrast 0.5) |
| Epochs | 5 |
| Hardware | GPU (CUDA) on Google Colab |

All backbones are initialized from pretrained weights. Baselines use the standard `timm` classification head.

## Results

Best validation score over 5 epochs. Accuracy is overall accuracy; F1 is macro-averaged.

| Model | Accuracy | F1 (macro) | Images correct (of 300) |
|---|---|---|---|
| ResNet-50 | 1.0000 | 1.0000 | 300 |
| Plain ViT | 1.0000 | 1.0000 | 300 |
| EfficientNet-B0 | 0.9933 | 0.9933 | 298 |
| **SpaceFormer** | **0.9867** | **0.9867** | **296** |

SpaceFormer's validation accuracy by epoch: 76.3% → 95.3% → 84.7% → 96.7% → 98.7%. It was still improving at epoch 5, and its epoch-3 drop shows it is less stable than the baselines.

## How to read these numbers

- **The gap is 4 images out of 300.** On a single run, that is not evidence either way.
- **The task is too easy.** ResNet-50 reached 100% in its first epoch. The three classes are simple shapes on a black background, so a strong pretrained model solves them almost immediately.
- **This dataset cannot test the idea.** It has no real lighting changes (only the color jitter used in training) and no real scale variation beyond randomly sized shapes. The two modifications have nothing specific to help with.
- **"Scale-aware" is not fully exercised.** The code always passes `scale_idx=0`, so only one of the four scale vectors is ever used. Scale awareness needs real scale labels or a multi-scale input to matter.
- **The new modules start untrained.** The pretrained patch embedding and positional embedding are discarded and replaced with randomly initialized ones, which may explain the slower start.

## Limitations

- Single run per model, no random seeds set, so results will vary between runs.
- The best epoch was chosen on the same validation set used for reporting. There is no separate test set.
- Synthetic data only; no real spacecraft imagery.
- No ablation (SpaceFormer with each modification removed), so the notebook cannot say which part helps or hurts.

## What comes next

- Evaluate on a real space-object dataset (the notebook notes mention SPARK) with 20–30 epochs.
- Run multiple seeds and report mean ± standard deviation.
- Add ablations: patch embedding only, positional bias only, both.
- Feed real scale information so the scale-aware part does something.

## Run it

1. Open `softcomputing_1_.ipynb` in Google Colab and select a GPU runtime.
2. Run all cells in order. The first cell installs `timm`, `einops`, `torchmetrics`, `matplotlib` and `seaborn`.
3. The notebook generates the dataset in `/content/space_trial_dataset`, trains all four models, and saves `comparison.png`.

**Requirements:** Python 3, PyTorch, torchvision, timm, einops, torchmetrics, Pillow, NumPy, matplotlib, seaborn.
