# Fruit Image Classifier (CNN)

A convolutional neural network that classifies fruit images into three categories.

### Dataset

Use Fruits-360 or another labeled image dataset. Arrange images in matching class folders under `dataset/train` and `dataset/test`. The script expects three classes. For example

```text
dataset/
  train/
    apple/
    banana/
    orange/
  test/
    apple/
    banana/
    orange/
```

### Install packages

```bash
python -m pip install -r Requirements.txt
```

### Train the model

Run from the repository root after preparing the dataset

```bash
python Fruit_classifier.py
```

The script resizes images to 100 × 100, trains for 8 epochs, and saves `fruit_classifier_model.h5`.
