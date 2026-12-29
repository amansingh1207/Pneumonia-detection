# Reproducing the experiments

Detailed setup, commands and settings for every stage. For the project summary and results, see the [main README](../README.md).

References such as `#21` or `PR #24` point to issues and pull requests in the [original team repository](https://github.com/Abhishek-Singh-2008/Pneumonia-detection).

## Setup and how to run

**Framework:** PyTorch. **Where we run:** Kaggle notebooks (free GPU, dataset attaches directly). The same code runs on Colab or locally by pointing it at the data.

### On Kaggle (recommended)
1. Create a new notebook, or upload one from `notebooks/`.
2. **Add Input** → search `chest-xray-pneumonia` → add *Chest X-Ray Images (Pneumonia)* by Paul Mooney.
3. Settings: turn **Internet on** (the first cell clones the original team repository). Turn a GPU on for training notebooks.
4. Run All. The first cell clones the repo and the data root is found automatically.

### On Colab or locally
```bash
git clone https://github.com/amansingh1207/Pneumonia-detection.git
cd Pneumonia-detection
pip install -r requirements.txt
# Download the dataset (needs a Kaggle API token in ~/.kaggle/)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data --unzip
```
After unzipping, `data/chest_xray/{train,val,test}/` must exist. Data stored elsewhere can be used by setting `PNEUMONIA_DATA_ROOT` to the folder that contains `train/`, `val/` and `test/`.

### Notebooks
| Notebook | Stage | What it does |
|---|---|---|
| `notebooks/01_eda.ipynb` | 1.1 | Class counts, patients, image sizes and modes, sample grid → `results/stage1_eda/` |
| `notebooks/03_gradcam_masks.ipynb` | 3 | Self-checks, lung masks for all images, Grad-CAM + attention metric for both models, figures → `results/stage3/` |

### Splits (Stage 1.2)
The split CSVs are already committed in `data/splits/`. **Every stage uses these files; do not make new splits.**

| Split | Images | NORMAL | PNEUMONIA | Patients |
|---|---|---|---|---|
| train | 4,578 | 1,180 | 3,398 (74.2%) | 3,218 |
| val | 654 | 169 | 485 (74.2%) | 451 |
| test (official) | 624 | 234 | 390 (62.5%) | 428 |

- Patient-level and stratified: no patient appears in two splits. The val split is 12.5% of each class in the train + official-val pool.
- Stricter grouping for train/val (PR #23 review): all pneumonia images of `person{N}` (bacterial **and** viral) are kept on the same side, so train and val share no `person{N}` even if both types belong to one child. The `patient_id` column keeps the #21 rule.
- Columns: `image_id, filepath, label, label_name, patient_id, official_folder, split`. `filepath` is relative to the data root.
- `data/splits/split_summary.json` holds the counts and the class weight `pos_weight` = 0.347263 (#NORMAL / #PNEUMONIA in train), for `BCEWithLogitsLoss`.
- In code: `from src.data.splits import load_split, load_pos_weight`.
- To regenerate (gives identical files on any OS and library version): `python -m src.data.splits`.

### Data loader (Stage 1.3)
```python
from src.data.dataset import get_dataloaders
loaders = get_dataloaders(batch_size=32)          # dict: train / val / test
for images, labels, image_ids in loaders["train"]:  # images: (B, 3, 224, 224)
    loss = criterion(model(images).squeeze(1), labels.float())
```
- Every image: grayscale → 3 channels → plain resize to 224×224 → ImageNet mean/std.
- Train only: random rotation ±10°. No horizontal flip.
- Only train is shuffled. Shuffling and workers are seeded; call `src.utils.set_seed()` at the start of every script.
- Check: `python -m src.data.check_loader` loads every image once → `results/stage1_loader/`.

### Baseline CNN (Stage 1.4)
```bash
python -m src.train_baseline          # GPU recommended; a few minutes on a Kaggle T4
```
- Model: `src/models/custom_cnn.py`, 5 conv blocks → global average pooling → 1 logit (2.35 M parameters).
- Grad-CAM layer: `features.block5.conv2` (`src.config.LAST_CONV_LAYER["custom_cnn"]`).
- Training: `BCEWithLogitsLoss(pos_weight)`, Adam (lr 1e-3, weight decay 1e-4), batch 32, ReduceLROnPlateau on val loss, early stopping on **val loss** (patience 5). The test set is evaluated once with the best checkpoint.
- Outputs: `results/stage1_metrics.csv`; `results/stage1_baseline/` (training history, val/test predictions per `image_id`, curves, confusion matrices, ROC, settings).
- Weights: `custom_cnn_best.pth` in the [shared Google Drive folder](https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA?usp=sharing). Load with:
  ```python
  ckpt = torch.load("custom_cnn_best.pth", map_location="cpu", weights_only=False)
  model = CustomCNN(); model.load_state_dict(ckpt["model_state"])
  ```
- The shared training loop `src/train.py` and metrics `src/metrics.py` are reused in Stage 2.

### DenseNet-121 (Stage 2)
CheXNet-style transfer learning on the same splits, loader and metrics as the baseline. Run in this order (GPU recommended; each step takes a few minutes on a Kaggle T4):
```bash
python -m src.train_densenet                                           # 2.1 Phase A: backbone frozen, only the new 1-logit layer
python -m src.finetune_densenet --run-name lr1e-4_bs16 --batch-size 16 # 2.2 Phase B: whole network, low learning rate
python -m src.finetune_densenet --run-name lr1e-4                      # other tuning runs (see the tuning table below)
python -m src.finetune_densenet --run-name lr5e-5 --lr 5e-5
python -m src.evaluate_densenet                                        # 2.3 test evaluation + comparison with the baseline
```
- Model: `src/models/densenet121.py`, ImageNet-pretrained DenseNet-121, final 1000-class layer replaced by one logit (6.95 M parameters). Same preprocessing as the baseline (ImageNet mean/std, grayscale → 3 channels), so nothing in the pipeline changes.
- **Phase A** (`train_densenet.py`): backbone frozen (BatchNorm kept in eval mode), only 1,025 parameters trained. Adam lr 1e-3, batch 32, early stopping on val loss. Val AUC 0.990.
- **Phase B** (`finetune_densenet.py`): starts from the Phase A weights, all layers trained with a low learning rate (Adam, weight decay 1e-4, ReduceLROnPlateau, early stopping on val loss, patience 4).
- **Tuning (val only):** three runs, the best one is chosen by the lowest **val loss**. The val AUCs (0.998 to 0.9995) are too close to separate the runs, which is why val loss is the selection criterion. The test set is not used for any choice and is evaluated once, for the chosen model.

  | Run | Learning rate | Batch size | Best epoch | Val loss | Val AUC |
  |---|---|---|---|---|---|
  | `lr1e-4_bs16` (chosen) | 1e-4 | 16 | 3 | 0.0139 | 0.9995 |
  | `lr1e-4` | 1e-4 | 32 | 2 | 0.0206 | 0.9994 |
  | `lr5e-5` | 5e-5 | 32 | 8 | 0.0278 | 0.9984 |

- Grad-CAM layer: `relu`, the named ReLU module after the last feature map. Its output is the **post-ReLU** 1024 × 7 × 7 map (`src.config.LAST_CONV_LAYER["densenet121"]`; changed from `features.norm5` after the PR #24 review). It is not in-place, so Grad-CAM hooks see unmodified values. Get it with `model.get_submodule("relu")`. The module has no parameters, so the saved weights load unchanged.
- Outputs: `results/stage2_metrics.csv` (val and test, agreed columns), `results/stage2_comparison.csv` (baseline vs DenseNet-121 on the test set), `results/stage2_phaseA/`, `results/stage2_phaseB/` (every run + `tuning.csv`), `results/stage2_densenet/` (predictions per `image_id`, confusion matrices, ROC, settings).
- Weights: `densenet121_phaseA_best.pth` and `densenet121_phaseB_lr1e-4_bs16_best.pth` (final model) in the shared Google Drive folder. Load with:
  ```python
  from src.models.densenet121 import DenseNet121Classifier
  ckpt = torch.load("densenet121_phaseB_lr1e-4_bs16_best.pth", map_location="cpu", weights_only=False)
  model = DenseNet121Classifier(pretrained=False); model.load_state_dict(ckpt["model_state"])
  ```

### Lung masks, Grad-CAM and the attention metric (Stage 3)
Easiest: run `notebooks/03_gradcam_masks.ipynb` on Kaggle (GPU and Internet on). The same steps from a terminal:
```bash
pip install torchxrayvision                       # pretrained lung segmentation model (not preinstalled on Kaggle)
python -m src.explain.check_explain               # self-checks on synthetic data, no dataset needed
python -m src.masking.lung_masks --zip            # 3.2 lung masks for all 5,856 images + eye-check figures
python -m src.explain.run_gradcam --checkpoint-dir <folder with both .pth files> --mask-dir <lung mask folder>   # 3.3
```
- **Lung masks** (`src/masking/lung_masks.py`): torchxrayvision's pretrained PSPNet (ChestX-Det, adult X-rays); its left and right lung outputs are joined. The whole image is resized without cropping, exactly like the classifier input, so masks line up pixel by pixel with the heatmaps. Saved as `{image_id}.png`, 224 × 224, binary (0 = background, 255 = lung, #21 row 14). Read them with `load_mask(mask_dir, image_id)` / `load_masks(...)`. The masks are on the team Drive ([`lung_masks.zip`](https://drive.google.com/file/d/1ijzEW5sEwMmEbyUQfpTLJ7Oehl5IKqpr/view?usp=sharing)), not in the repo.
  - **Known limitation:** the segmentation model was trained on adult X-rays. On a pneumonia image where a lung is white from consolidation, it can miss most of that lung (seen on `PNEUMONIA_test_person100_bacteria_475` during testing). Heatmap mass on the missed part then counts as *outside* the lung, so `attention_in_lung` can be too low for pneumonia images. Such masks are flagged in `results/stage3/lung_mask_summary.csv` (one lung under 5% of the image or under 40% of the other lung) and shown in `lung_masks_flagged.png` for the eye check.
- **Grad-CAM** (`src/explain/gradcam.py`): one function `grad_cam(model, images, layer)` for both models. It explains the **predicted** class: +logit when the image is predicted PNEUMONIA, −logit when predicted NORMAL (#21). Layers (post-ReLU, `GRADCAM_LAYER`): custom CNN `features.block5.relu2` (256 × 14 × 14), DenseNet-121 `relu` (1024 × 7 × 7). The custom CNN entry in `src/config.py` (`features.block5.conv2`) is the same convolution before its BatchNorm and ReLU; the post-ReLU output is the standard Grad-CAM input, so Stage 3 uses `relu2`.
- **Attention metric** (`src/explain/attention.py`): `attention_in_lung(cams, masks)` = heatmap inside the lung mask / whole heatmap. It is reported next to its chance level `lung_area` (what an evenly spread heatmap would score) and `border_fraction` (share in the outer 10% band, where text markers sit). Stage 4 calls the same function on the masked model.
- `run_gradcam.py` runs both models on all 624 test images, first checks that its test metrics equal the committed Stage 1/2 numbers (right weights loaded), and fills `attention_in_lung` in `results/stage3_metrics.csv`. Figures use a fixed sample of 50 test images (25 per class, up to 8 per class misclassified by at least one model, the same images for both models): `results/stage3/sample_images.csv`.

### Lung-masked DenseNet-121 and cross-test (Stage 4)
Stage 4.1 trained and selected the masked DenseNet-121 using validation loss only. The saved training summary confirms the Stage 2 settings and the 4,578/654/624 split alignment; no test metrics were computed during training.

On Kaggle, attach the Chest X-Ray Images (Pneumonia) dataset and run the complete Stage 4.1 pipeline from a fresh checkout. The runner performs full training by default; set `STAGE4_SMOKE=1` for a one-epoch-per-phase smoke run:
```bash
git clone --branch stage4-masking-report https://github.com/Abhishek-Singh-2008/Pneumonia-detection.git /kaggle/working/Pneumonia-detection
STAGE4_REPO=/kaggle/working/Pneumonia-detection \
  python /kaggle/working/Pneumonia-detection/kaggle/run_masked_training.py
```
The runner reuses or downloads the Stage 3 masks, creates masked copies, trains Phase A then Phase B, and writes `/kaggle/working/stage4_bundle.zip`. Download that bundle to retain the checkpoints and results. The masked image copies and masks are temporary Kaggle scratch data under `/kaggle/temp/stage4/`; they are not included in the bundle and can be regenerated from the original dataset and shared masks.

Run the final masked test evaluation, the Stage 2 unmasked-checkpoint cross-test on masked test images, and Grad-CAM attention for the masked model while the scratch data is still available:
```bash
python -m src.evaluate_masked --data-root /kaggle/temp/stage4/masked_chest_xray --mask-dir /kaggle/temp/stage4/lung_masks --checkpoint-root /kaggle/working/checkpoints
```
The checkpoint folder must contain `densenet121_masked_phaseB_best.pth` and `densenet121_phaseB_lr1e-4_bs16_best.pth`. The script verifies their saved training metadata and prediction alignment with the committed test split. The masked model's single test pass also produces Grad-CAM, avoiding a second pass for its metrics.

To regenerate the final AUC and prediction files without retraining, attach the Chest X-Ray dataset to Kaggle and download `stage4_bundle.zip`, `densenet121_phaseB_lr1e-4_bs16_best.pth`, and `lung_masks.zip` from the [team Drive folder](https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA). Put the downloaded files in `/kaggle/working/stage4-assets/`, then run from the repository root:

```bash
mkdir -p /kaggle/working/checkpoints /kaggle/temp/stage4/lung_masks
unzip /kaggle/working/stage4-assets/stage4_bundle.zip -d /kaggle/working/checkpoints
unzip /kaggle/working/stage4-assets/lung_masks.zip -d /kaggle/temp/stage4/lung_masks
cp /kaggle/working/stage4-assets/densenet121_phaseB_lr1e-4_bs16_best.pth /kaggle/working/checkpoints/
python -m src.masking.masked_dataset \
  --data-root /kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray \
  --mask-dir /kaggle/temp/stage4/lung_masks \
  --output-root /kaggle/temp/stage4/masked_chest_xray
python -m src.evaluate_masked \
  --data-root /kaggle/temp/stage4/masked_chest_xray \
  --mask-dir /kaggle/temp/stage4/lung_masks \
  --checkpoint-root /kaggle/working/checkpoints
```

Download `results/stage4_metrics.csv` and `results/stage4_masked_densenet/masked_test_predictions_attention.csv` from the Kaggle output to verify the AUC from the higher-precision predictions. This evaluation does not rerun either training phase.

Outputs: `results/stage4_metrics.csv` (matched masked-model test metrics and lung attention), `results/stage4_cross_test_metrics.csv` (unmasked-trained model evaluated on masked images), `results/stage4_comparison.csv` (baseline, unmasked DenseNet and masked DenseNet), and per-image predictions/attention in `results/stage4_masked_densenet/`. The evaluator ran on Kaggle GPU over the 624-image committed test split; the test set was not used for training or model selection.

## Shared files (Google Drive)

Team folder: https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA?usp=sharing

| File | Stage | What it is |
|---|---|---|
| `custom_cnn_best.pth` | 1 | Custom CNN baseline, best epoch by val loss |
| `densenet121_phaseA_best.pth` | 2 | DenseNet-121 after Phase A (head only) |
| `densenet121_phaseB_lr1e-4_bs16_best.pth` | 2 | DenseNet-121 final model (fine-tuned, chosen by val loss) |
| [`lung_masks.zip`](https://drive.google.com/file/d/1ijzEW5sEwMmEbyUQfpTLJ7Oehl5IKqpr/view?usp=sharing) | 3 | Lung masks for all 5,856 images: `{image_id}.png`, 224 × 224, 0 = background, 255 = lung, plus `areas.csv` (left/right lung area). Unzip and pass the folder as `mask_dir` to `src.masking.lung_masks.load_mask` |
| [`stage4_bundle.zip`](https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA) | 4 | Masked DenseNet-121 Phase A/B checkpoints and Stage 4.1 training outputs |
| [`densenet121_masked_phaseB_best.pth`](https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA) | 4 | Selected lung-masked DenseNet-121 Phase B checkpoint (best validation loss) |

Stage 4 checkpoints are not stored in GitHub. The selected masked Phase B checkpoint is available in the [team Drive folder](https://drive.google.com/drive/folders/1-IldsdQnswOB-PVVcwLyYlijN_4TlTYA) and is also included in the Kaggle-generated `stage4_bundle.zip`.

