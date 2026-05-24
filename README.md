# Pix2Pix GAN for Image-to-Image Translation

## Overview

This project implements a **Pix2Pix Generative Adversarial Network (GAN)** using TensorFlow and Keras for paired image-to-image translation tasks.

The model learns a mapping from an input image domain to a target image domain using a conditional GAN architecture based on the original Pix2Pix paper:

> *Image-to-Image Translation with Conditional Adversarial Networks*
> Phillip Isola et al.

This implementation uses:

* U-Net Generator
* PatchGAN Discriminator
* Adversarial + L1 Loss
* TensorFlow / Keras backend

---

# Features

* Pix2Pix conditional GAN implementation
* Paired dataset loading
* PatchGAN discriminator
* U-Net generator with skip connections
* Automatic sample image saving
* Model checkpoint saving
* Training loss visualization
* Reproducible training using random seeds

---

# Requirements

Install the required dependencies:

```bash
pip install tensorflow numpy matplotlib 
```

Recommended versions:

* Python 3.11
* TensorFlow 2.16+
* NumPy 1.26+
* Matplotlib 3.8+

---

# Dataset Format

The dataset must contain paired images where:

* Left half = source image
* Right half = target image

Example:

```text
| Source Image | Target Image |
```

Each image should have size:

```text
256 x 512
```

which is split internally into:

* Source: `256 x 256`
* Target: `256 x 256`

Place training images inside:

```text
maps/train/
```
Data from: http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/maps.tar.gz
Also find other datasets here: http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/
---

# Training

Run the training script:

```bash
python pix2pix.py
```

---

# Hyperparameters

Main hyperparameters in `pix2pix.py`:

```python
epochs = 100
batch_size = 1
learning_rate = 0.0002
beta_1 = 0.5
dropout_rate = 0.5
```

---

# Architecture

## Generator

The generator is based on a U-Net encoder-decoder architecture:

* Downsampling encoder blocks
* Bottleneck layer
* Upsampling decoder blocks
* Skip connections

Output activation:

```python
tanh
```

---

## Discriminator

The discriminator is a PatchGAN classifier that classifies local image patches as:

* Real
* Fake

Loss:

```python
Binary Crossentropy
```

---

# Loss Function

The Pix2Pix generator uses a combined loss:

```text
Generator Loss =
Adversarial Loss + λ × L1 Loss
```

where:

```text
λ = 100
```

This helps preserve image structure while generating realistic outputs.

---


# Notes

* Pix2Pix models often require many epochs before generating meaningful outputs.
* GPU training is strongly recommended for faster convergence.

---

# References

1. Isola, P., Zhu, J. Y., Zhou, T., & Efros, A. A.
   *Image-to-Image Translation with Conditional Adversarial Networks*
   CVPR 2017

2. TensorFlow Documentation
   https://www.tensorflow.org/

3. Keras Documentation
   https://keras.io/

