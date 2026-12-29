# Trustworthy Pneumonia Detection from Chest X-rays

**A pneumonia classifier can score 0.97 AUC and still pay little attention to the lungs. This project measures that.**

We trained CNNs to detect pneumonia in children's chest X-rays, then used Grad-CAM and lung segmentation to check *where* the models look: at the lungs, or at shortcuts such as text labels, markers and image borders.

📄 **[Read the full project report (PDF, 15 pages)](report/project_report.pdf)**

`PyTorch` · `DenseNet-121` · `Grad-CAM` · `Transfer learning` · `Medical imaging`

![Grad-CAM heatmaps focusing on text labels, timestamps and markers outside the lungs](results/stage3/shortcut_examples.png)

*Hand-picked examples of attention outside the lungs. Red = high Grad-CAM attention, green outline = lung mask. In panels 1–4, DenseNet-121 focuses on exposure labels, timestamps and scanner text.*

## Key findings

- **High accuracy did not mean lung-focused attention.** DenseNet-121 reached 0.971 test AUC, but only 39.5% of its Grad-CAM attention fell inside the lungs. An evenly spread heatmap would score 37.7%.
- **Training on lung-masked images shifted attention at almost no cost.** Lung attention rose to 51.8%, while accuracy stayed similar (87.0% vs 87.3%).
- **Masking did not fix the errors.** About a third of normal test X-rays were still classified as pneumonia, and 68 of those false positives were shared by the masked and unmasked models.

## Results

Test set: 624 images (234 normal, 390 pneumonia), used only for final evaluation.

| Model | Training images | Accuracy | Recall | F1 | AUC | Attention in lungs |
|---|---|---|---|---|---|---|
| Custom CNN (baseline) | Original | 0.801 | 0.982 | 0.861 | 0.902 | 43.4% |
| DenseNet-121 | Original | **0.873** | **0.997** | **0.908** | 0.971 | 39.5% |
| DenseNet-121 | Lung-masked | 0.870 | 0.995 | 0.906 | **0.976** | **51.8%** |

The lung-masked model is evaluated on lung-masked test images. Source: [`results/stage4_comparison.csv`](results/stage4_comparison.csv).

## My contribution

This was a four-person team project. I am **Aman Singh** ([@amansingh1207](https://github.com/amansingh1207)), and I built **Stage 3: explainability and shortcut analysis**:

- **Grad-CAM** for both the custom CNN and DenseNet-121, explaining the predicted class ([`gradcam.py`](src/explain/gradcam.py))
- **Lung masks** for all 5,856 X-rays using a pretrained PSPNet, with automatic flagging of implausible masks and a manual check of a sample ([`lung_masks.py`](src/masking/lung_masks.py))
- **A lung-attention metric**, reported against its chance level so that the percentage is meaningful ([`attention.py`](src/explain/attention.py))
- **Shortcut and robustness analysis** over all 624 test images ([`results/stage3/`](results/stage3))

See [my commits](https://github.com/Abhishek-Singh-2008/Pneumonia-detection/commits/main/?author=amansingh1207) and [my pull request](https://github.com/Abhishek-Singh-2008/Pneumonia-detection/pull/25) in the original team repository.

## How it works

1. **Data:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), 5,856 paediatric X-rays. The official validation set has only 16 images, so we built a new patient-level split with no patient in more than one set.
2. **Baseline:** a five-block CNN trained from scratch.
3. **Stronger model:** an ImageNet-pretrained DenseNet-121. We trained the new output layer first, then fine-tuned the whole network, choosing the model on validation loss only.
4. **Attention check:** `lung attention = Grad-CAM heat inside the lung mask ÷ total Grad-CAM heat`
5. **Masking experiment:** we blacked out everything outside the lungs, retrained DenseNet-121 and compared the two models.

![Share of Grad-CAM attention inside the lungs for each model and outcome](results/stage3/attention_boxplot.png)

*Lung attention per test image for the two models trained on original images. The red line is the average lung area, i.e. the chance level.*

## Run it

```bash
git clone https://github.com/amansingh1207/Pneumonia-detection.git
cd Pneumonia-detection
pip install -r requirements.txt

# Check the Grad-CAM and attention code on synthetic data (no dataset needed)
python -m src.explain.check_explain
```

The easiest way to reproduce the explainability results is to run [`03_gradcam_masks.ipynb`](notebooks/03_gradcam_masks.ipynb) on Kaggle with a GPU. Dataset setup, training commands and model weights are covered in [**docs/REPRODUCE.md**](docs/REPRODUCE.md).

<details>
<summary><b>Repository structure</b></summary>

```
├── src/
│   ├── data/          # indexing, patient-level splits, data loader
│   ├── models/        # custom CNN and DenseNet-121
│   ├── explain/       # Grad-CAM, lung-attention metric, robustness analysis
│   ├── masking/       # lung masks and lung-masked dataset
│   └── *.py           # training, evaluation, shared settings and metrics
├── notebooks/         # data exploration, Grad-CAM and lung masks
├── kaggle/            # Kaggle runner for lung-masked training
├── data/splits/       # fixed train/val/test splits (images not included)
├── results/           # metrics, predictions and figures
├── report/            # project report (PDF and LaTeX source)
├── tests/             # tests for the masked evaluation
└── docs/              # detailed reproduction guide
```

</details>

## Limitations

- **Research project only, not for clinical use.** The data covers children only, and we did not test on another dataset.
- **There is a large validation–test gap.** DenseNet-121 scored 98.5% accuracy on validation but 87.3% on test, mostly because of false positives.
- **The lung masks are imperfect.** The segmentation model was trained on adult X-rays and can miss lungs affected by pneumonia. In a manual check, 19 of 24 random masks were correct.
- **Grad-CAM shows where a model attends, not why it decides.** The examples suggest shortcut use but do not prove that the text caused the errors.

## Team

| Member | Contribution |
|---|---|
| [Abhishek Singh](https://github.com/Abhishek-Singh-2008) | Data pipeline, patient-level splits, baseline CNN |
| [Ajit Yadav](https://github.com/Ajit2908) | DenseNet-121 transfer learning and model comparison |
| **[Aman Singh](https://github.com/amansingh1207)** | **Grad-CAM, lung masks, attention metric, shortcut analysis** |
| [Himanshu Kumar](https://github.com/Himanshu-86) | Lung-masked training, final evaluation, report assembly |

This is my fork of the [original team repository](https://github.com/Abhishek-Singh-2008/Pneumonia-detection).

## Project report

[**Trustworthy Pneumonia Detection from Chest X-rays with Grad-CAM Validation**](report/project_report.pdf), by Abhishek Singh, Ajit Yadav, Aman Singh and Himanshu Kumar, 2026. I worked on Section 6, on Grad-CAM, lung masks and lung attention.

*This is a course project report formatted with the ELCVIA journal template. It has not been submitted to or published in the journal.*

## References

1. P. Rajpurkar et al., *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning*, 2017. [arXiv:1711.05225](https://arxiv.org/abs/1711.05225)
2. R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
