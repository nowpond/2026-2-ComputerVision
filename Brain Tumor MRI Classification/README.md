# Brain Tumor MRI Classification

**Four-class brain MRI classification with a 14-layer CNN built in PyTorch**

This project classifies brain MRI images into `glioma_tumor`, `meningioma_tumor`, `no_tumor`, and `pituitary_tumor`. Developed as a computer vision course assignment, it implements data preparation, model training, checkpoint selection, and test evaluation in a single notebook.

**[View the notebook](Brain_Tumor_MRI_Classification.ipynb)** · Python · PyTorch · Google Colab

## Features

- Image and label loading with `CustomDataset` and batch processing with `DataLoader`
- Stratified training/validation split and normalization using training-set statistics
- Six augmentation techniques applied only to training images
- A CNN with 12 convolutional layers and two fully connected layers
- Learning rate scheduling and early stopping based on validation loss, with checkpoint selection based on validation accuracy
- Per-class metrics, a confusion matrix, learning curves, and misclassified image examples

## Getting Started

### 1. Open the notebook

Open `Brain_Tumor_MRI_Classification.ipynb` in Google Colab and select a GPU runtime. The code checks for CUDA availability and falls back to the CPU when CUDA is unavailable.

The main dependencies are listed below. If they are missing from your environment, install them in a notebook cell:

```python
%pip install torch torchvision numpy pandas matplotlib pillow scikit-learn ipython
```

### 2. Prepare the dataset

Obtain the brain MRI dataset provided for the course separately. The notebook does not include an automatic dataset download.

The dataset root must contain `Training` and `Testing` folders, each with the four class folders below. Supported image extensions are `.jpg`, `.jpeg`, and `.png`.

| Split | Required folders |
|---|---|
| Original training set | `Training/glioma_tumor`, `Training/meningioma_tumor`, `Training/no_tumor`, `Training/pituitary_tumor` |
| Final test set | `Testing/glioma_tumor`, `Testing/meningioma_tumor`, `Testing/no_tumor`, `Testing/pituitary_tumor` |

### 3. Set the paths and run all cells

Update `DATA_SOURCE` in the first code cell to point to your data. Use one of the following options.

**Using a folder in Google Drive**

```python
DATA_SOURCE = "/content/drive/MyDrive/BrainMRI"
OUTPUT_ROOT = "/content/drive/MyDrive/BrainMRI_results"
```

Here, `BrainMRI` is the parent folder containing `Training` and `Testing`. The notebook prompts you to mount Google Drive when a Drive path is used.

**Using a ZIP file uploaded to Colab**

```python
DATA_SOURCE = "/content/archive (4).zip"
OUTPUT_ROOT = "/content/mri_results"
```

The ZIP must contain exactly one dataset root with both `Training` and `Testing` folders. The notebook extracts it automatically.

Run all cells in order after setting the paths. A full run includes model training. The final cell prints the results directory. If you use Colab's temporary storage, download the results before the runtime closes.

## Dataset

A stratified 15% split of the original `Training` folder is used for validation. The `stratify` argument in `train_test_split` preserves class proportions, while the existing `Testing` folder is reserved for final evaluation.

| Class | Original Training | Training split | Validation split | Test |
|---|---:|---:|---:|---:|
| Glioma | 826 | 702 | 124 | 100 |
| Meningioma | 822 | 698 | 124 | 115 |
| No tumor | 395 | 336 | 59 | 105 |
| Pituitary tumor | 827 | 703 | 124 | 74 |
| **Total** | **2,870** | **2,439** | **431** | **394** |

The original training set is imbalanced, with fewer `no_tumor` images than images in the other classes. Evaluation includes per-class metrics and macro averages alongside overall accuracy.

### Preprocessing and Augmentation

Images are converted to three-channel RGB and resized to 128×128. Pixel values are scaled to `[0, 1]`, then normalized using channel means and standard deviations computed from the unaugmented training split. The same normalization statistics are applied to validation and test images.

The following augmentations are applied only to the training set:

| Technique | Setting |
|---|---|
| Horizontal flip | Probability 0.5 |
| Rotation | ±15° |
| Translation | Up to 10% of image width and height |
| Scaling | 0.9–1.1× |
| Brightness adjustment | ±10% or ±15% |
| Contrast adjustment | ±10% or ±15% |

Two candidates with different brightness/contrast strengths are each trained for one epoch using identical initial weights and image order. The candidate with higher validation accuracy is selected; ties are broken by lower validation loss, then lower augmentation strength. Training continues from epoch 2 with the selected weights and Adam state. The saved run selected ±15%.

## Model Architecture

The model takes a `3 × 128 × 128` image and outputs probabilities for four classes. Each block repeats `Conv → BatchNorm → ReLU` three times, followed by max pooling.

| Stage | Components | Output shape (C × H × W) |
|---|---|---|
| Input | RGB MRI | 3 × 128 × 128 |
| Block 1 | Three convolutions with 32 channels + MaxPool | 32 × 64 × 64 |
| Block 2 | Three convolutions with 64 channels + MaxPool | 64 × 32 × 32 |
| Block 3 | Three convolutions with 128 channels + MaxPool | 128 × 16 × 16 |
| Block 4 | Three convolutions with 256 channels + MaxPool | 256 × 8 × 8 |
| Classifier | Flatten → Dropout(0.5) → FC(256) → BN → ReLU → Dropout(0.5) → FC(4) → Softmax | Four probabilities |

All convolutions use 3×3 kernels, stride 1, and padding 1. Max pooling uses a 2×2 kernel with stride 2. Following the assignment's counting convention, the 12 convolutional layers and two fully connected layers form a 14-layer network.

`model(x)` returns Softmax probabilities. During training and validation, `return_logits=True` supplies pre-Softmax logits to `CrossEntropyLoss`.

## Training Configuration

| Parameter | Setting |
|---|---|
| Optimizer | Adam |
| Loss | CrossEntropyLoss |
| Initial learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 20, including the selected candidate's first epoch |
| Learning rate schedule | Reduce by a factor of 10 after 3 consecutive epochs without improvement in validation loss |
| Early stopping | Stop after 5 consecutive epochs without improvement in validation loss |
| Checkpoint selection | Highest validation accuracy; retain the earlier checkpoint on a tie |
| Random seed | 42 |

Training and validation loss and accuracy are recorded after each epoch. For final evaluation, the best checkpoint is reloaded and test predictions are computed once. These predictions are reused for all test metrics and visualizations.

## Results

The following values are taken from the execution outputs saved in the notebook.

| Metric | Result |
|---|---:|
| Selected epoch | 20 |
| Best validation accuracy | 93.04% |
| Test accuracy | **70.05% (276 / 394)** |
| Macro F1-score | **0.6719** |
| Misclassified images | 118 / 394 |

| Class | Precision | Recall | F1-score | Test images |
|---|---:|---:|---:|---:|
| Glioma | 0.8621 | 0.2500 | 0.3876 | 100 |
| Meningioma | 0.7538 | 0.8522 | 0.8000 | 115 |
| No tumor | 0.5789 | 0.9429 | 0.7174 | 105 |
| Pituitary tumor | 0.8438 | 0.7297 | 0.7826 | 74 |
| **Macro average** | **0.7597** | **0.6937** | **0.6719** | **394** |

There is a gap between validation and test accuracy. Glioma recall is particularly low at 0.25, highlighting the need to examine class-specific errors alongside overall accuracy.

The [notebook outputs](Brain_Tumor_MRI_Classification.ipynb) include an original image with augmented versions, learning curves, a confusion matrix with counts and row-wise percentages, and eight misclassified images labeled with their true and predicted classes.

Although the random seed is fixed, results may vary with the execution environment and package versions. The saved execution log records a Tesla T4 GPU and PyTorch `2.14.1+cu130`; the complete dependency versions are not pinned.

## Output Files

Results are saved under `OUTPUT_ROOT/<timestamp>/`.

| File | Contents |
|---|---|
| `best_model.pt` | Best model weights, selected epoch, validation accuracy, augmentation strength, class order, normalization statistics, and input size |
| `class_distribution.csv` | Image counts by class and split |
| `augmentation_trials.csv` | First-epoch metrics for both augmentation candidates and the selection result |
| `history.csv` | Per-epoch learning rate, training/validation loss, and accuracy |
| `test_predictions.csv` | True labels, predicted labels, and class probabilities for each test image |
| `test_metrics.csv` | Per-class and macro evaluation metrics |
| `summary.csv` | Test accuracy, best epoch, and best validation accuracy |
| `augmentation.png` | One original image and six augmented versions |
| `learning_curves.png` | Training and validation loss and accuracy curves |
| `confusion_matrix.png` | Confusion matrix with counts and row-wise percentages |
| `misclassified.png` | Misclassified images with true and predicted labels; generated when errors are present |

Saved notebook outputs do not contain model weights. Inference without retraining requires a separately saved `best_model.pt` checkpoint.

## Assignment and References

The implementation follows the architecture and training requirements in `Assignment-Detail.pdf`. Its Dataset/DataLoader design and training/evaluation workflow are based on the course slides `CNN-Dataset_Class.pptx` and `Training Pipeline.pptx`.