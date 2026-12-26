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


### Troubleshooting

#### Missing dataset folders

If you see `FileNotFoundError` or no images are loaded, check that `dataset/train/` and `dataset/test/` exist relative to the current working directory. Check folder spelling and capitalization, matching class folders, and readable image files.

#### Dependency errors

If you see `ModuleNotFoundError`, install the requirements in the same Python environment used to run the script. Check that your Python and TensorFlow versions are compatible. For HDF5 errors when saving or loading the model, check that `h5py` is installed.

#### Image shape mismatches

Resize images to 100 × 100 pixels and match the model’s expected channel count. For an RGB model, a single image has shape `(100, 100, 3)` and a batch of one has shape `(1, 100, 100, 3)`. Use the same pixel scaling for training and prediction.

#### Model file not found

Confirm training completed and `fruit_classifier_model.h5` was saved. Check that the loading path points to the saved file.
