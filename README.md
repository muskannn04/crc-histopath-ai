# crc-histopath-ai

Colorectal cancer histopathology classification (5 classes) on the EBHI dataset, with a Grad-CAM demo.
Final-year project. Based on Al-Damen et al., Technologies 2026, 14, 249.

## Classes
Normal, Polyp, Low-grade IN, High-grade IN, Adenocarcinoma

## Method
- Dataset: EBH-HE-IDS, 5,532 images at 40x, 100x, 200x, 400x.
- Split by case (patient), so no case appears in both train and test.
- Transfer learning from ImageNet, class-weighted loss, cosine learning-rate schedule.
- Models: ResNet-50 and EfficientNet-B0. Final model chosen by validation macro-F1.

## Results (same 148 test images at 100x)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| V1 ResNet-50 baseline | 0.80 | 0.65 |
| V2 ResNet-50 + class weights | 0.78 | 0.67 |
| V2 EfficientNet-B0 + class weights | 0.79 | 0.66 |
| V2b EfficientNet-B0, all magnifications | 0.84 | 0.73 |

On the larger test set (743 images, all magnifications), V2b scores 0.80 accuracy and 0.72 macro-F1.

Notes: one training run per model (one random seed). Normal (6 images) and High-grade IN (10 images) have very few test images at 100x, so their scores are noisy. The case-level split is stricter than a random image split, which likely explains why scores are lower than the paper's 97%.

## Run the demo
Install: pip install torch torchvision gradio pillow
Put the trained weights v2b_effb0_allmag.pth in the project root, then run: python app/app.py

Student research prototype. Not for medical use.
