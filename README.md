# Multiple Diseases Classification of the Lumbar Spine Using a Hybrid Deep Learning Framework with Clinical Explainability

A computer-aided diagnosis (CAD) system that automatically classifies lumbar spine X-ray images into four categories:
**Normal, Herniated Disc, Scoliosis, and Spondylolisthesis.**

## Overview
Low back pain is one of the leading causes of disability worldwide, and manual X-ray interpretation is slow and varies between observers. This project combines pre-trained CNNs for deep feature extraction with ensemble machine learning classifiers to give fast, accurate and explainable predictions, and wraps the model in a simple web interface for clinicians.

## Key Features
- Hybrid pipeline: CNN feature extraction + ensemble classification
- Feature extraction with ResNet50 (2048-d) and EfficientNetB0 (1280-d), both pre-trained on ImageNet
- Statistical and GLCM texture features (mean, median, variance, dissimilarity, correlation)
- Classifiers: XGBoost and Random Forest
- Explainability with Grad-CAM heatmaps showing the regions that influenced the prediction
- Web interface: upload an X-ray and get the predicted class with a confidence score in real time
- Automatic preprocessing: grayscale conversion and resizing to 224×224

## Results
| Model | Accuracy |
|---|---|
| ResNet50 + XGBoost | **97.37%** |
| EfficientNetB0 + Random Forest | 90.79% |

## Methodology
1. **Data collection:** vertebral X-ray dataset from Mendeley Data (Jordan University of Science and Technology and King Abdullah University Hospital), supplemented with herniated disc images
2. **Preprocessing:** resizing to 224×224 and grayscale conversion
3. **Feature extraction:** deep features from ResNet50 and EfficientNetB0, plus statistical and GLCM features
4. **Train/test split:** 80:20
5. **Classification:** XGBoost and Random Forest
6. **Evaluation:** accuracy, precision, recall, F1-score and confusion matrix
7. **Deployment:** web UI with prediction and Grad-CAM visualization

## Project Structure
