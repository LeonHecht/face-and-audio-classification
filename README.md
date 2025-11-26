# Assignment 2 – Deep Learning

This repository contains Jupyter notebooks and data for deep learning experiments on image-based face classification with FairFace and audio representation/ classification using 1D processing and convolutional neural networks.

## Repository contents

- `1d_procesamiento_audio.ipynb`: Preprocessing and representation of 1D audio signals (normalization, spectrograms, etc.).
- `2a_convolucion.ipynb`: Introduction to and experiments with convolutional neural networks (CNNs).
- `2b_rostros.ipynb`: Baseline face classification experiments using the FairFace dataset.
- `2b_rostros_finetune.ipynb`: Fine-tuning a pretrained model for face classification.
- `2b_rostros_finetune_head.ipynb`: Fine-tuning only the classifier head on top of frozen features.
- `2c_audio.ipynb`: Deep learning models applied to audio analysis / classification.
- `organize_fairface_data.ipynb`: Notebook script to organize the FairFace dataset into train/validation folders.
- `fairface_label_train.csv`, `fairface_label_val.csv`: FairFace label files for training and validation.
- `labels_tensor.pt`: Preprocessed label tensor (PyTorch format).

## Requirements

It is recommended to create a Python 3.9+ virtual environment and install common deep learning dependencies with PyTorch.

Example (using `venv` and `pip`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio
pip install jupyter matplotlib numpy pandas scikit-learn
```

Depending on the notebook, you may need additional packages (e.g., `tqdm`, `seaborn`, etc.). If you get a `ModuleNotFoundError` when running a notebook, install the missing package with `pip install <package>`.

## Usage

1. Activate your virtual environment (if applicable).
2. Start Jupyter Notebook or Jupyter Lab from the assignment folder:

```bash
jupyter notebook
```

3. Open any of the notebooks (`*.ipynb`) and run the cells in order.

## Data

The included FairFace CSV files (`fairface_label_train.csv` and `fairface_label_val.csv`) contain the paths and labels needed for the face notebooks. The `organize_fairface_data.ipynb` notebook helps structure the dataset in a format compatible with `torchvision.datasets.ImageFolder` or other loaders.

If you use your own copy of FairFace, make sure that the paths in the notebooks match the actual location of the images.

## Suggested data folder structure

A typical layout could be:

```text
data/
  fairface/
    train/
      <classes>/
    val/
      <classes>/
```

Review and adapt the paths in the notebooks according to your local organization.

## Notes

- Some notebooks may require a GPU to train models in a reasonable time.
- Adjust the batch size (`batch_size`), number of epochs (`num_epochs`), and image size according to the compute resources you have available.
