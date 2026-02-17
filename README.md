# 🧠 Modified U-Net with Attention & Transformer for Medical Image Segmentation

This project implements an advanced deep learning architecture for
**medical image segmentation** by combining:

-   U-Net architecture
-   DenseNet121 encoder (pretrained feature extractor)
-   Attention Gates
-   Transformer Encoder Block
-   BCE + Dice Hybrid Loss

The goal is to accurately segment regions of interest (such as lesions /
tumors / organs) from grayscale medical images.

------------------------------------------------------------------------

## 🚀 Key Features

### Hybrid Deep Learning Architecture

A customized segmentation network that improves spatial understanding
and boundary accuracy by integrating: - DenseNet121 Encoder - Attention
Gates - Transformer Block - U-Net Decoder

### Advanced Data Preprocessing & Augmentation

-   Resize & normalization
-   Random crop & padding
-   Rotation & affine transforms
-   Brightness/contrast adjustment
-   Noise injection & blur
-   Horizontal flipping

### Custom Loss Function (BCE + Dice Loss)

Loss = BinaryCrossEntropy + DiceLoss

### Evaluation Metrics

-   Accuracy
-   Precision
-   Recall
-   F1 Score
-   IoU (Jaccard Index)
-   Confusion Matrix

------------------------------------------------------------------------

## 🏗️ Architecture Overview

Input → DenseNet121 Encoder → Transformer → Attention U-Net Decoder →
Segmentation Mask

------------------------------------------------------------------------

## ⚙️ Training Details

  Parameter    Value
  ------------ ------------
  Input Size   256 × 256
  Channels     Grayscale
  Optimizer    Adam
  Loss         BCE + Dice
  Batch Size   8
  Epochs       50

------------------------------------------------------------------------

## 🧪 Use Cases

-   Tumor detection
-   Organ segmentation
-   Lesion identification
-   Biomedical research automation

------------------------------------------------------------------------

## ▶️ How to Run

pip install tensorflow opencv-python albumentations scikit-learn
matplotlib seaborn pillow natsort

Run the notebook: modified_unet_with_att_trans.ipynb

------------------------------------------------------------------------

## 📌 Conclusion

This project combines CNN spatial learning with Transformer global
reasoning to improve medical image segmentation accuracy compared to
traditional U-Net models.
