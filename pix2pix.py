import os
import random
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from datetime import datetime

from model import define_discriminator, define_generator, define_gan, train

# =========================
# SEED
# =========================
seed = 24
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

# =========================
# PATHS
# =========================
base_path = r"C:/Users/yathe/OneDrive/Dokumente/Python Scripts/pix2pix"
data_path = os.path.join(base_path, "maps/train")

path_model_plots = os.path.join(base_path, "model_plots")
path_models_saved = os.path.join(base_path, "saved_models")

os.makedirs(path_model_plots, exist_ok=True)
os.makedirs(path_models_saved, exist_ok=True)

# =========================
# LOAD DATA
# =========================
def load_images(path, size=(256, 512)):
    src, tar = [], []

    for file in os.listdir(path):
        img = load_img(os.path.join(path, file), target_size=size)
        img = img_to_array(img)

        src_img = img[:, :256, :]
        tar_img = img[:, 256:, :]

        src.append(src_img)
        tar.append(tar_img)

    return np.array(src), np.array(tar)

src_images, tar_images = load_images(data_path)

print("Loaded:", src_images.shape, tar_images.shape)

# =========================
# PREPROCESS
# =========================
def preprocess(data):
    X1, X2 = data
    X1 = (X1 - 127.5) / 127.5
    X2 = (X2 - 127.5) / 127.5
    return [X1, X2]

dataset = preprocess([src_images, tar_images])

# =========================
# HYPERPARAMETERS
# =========================
epochs = 10
batch_size = 1
lr = 0.0002
beta_1 = 0.5
alpha = 0.2
dropout = 0.5

# =========================
# MODELS
# =========================
image_shape = src_images.shape[1:]

d_model = define_discriminator(image_shape, lr, beta_1, alpha)
g_model = define_generator(dropout, alpha)
gan_model = define_gan(g_model, d_model, image_shape, lr, beta_1)

# =========================
# TRAIN
# =========================
print("Starting training...")
start = datetime.now()

train(
    d_model,
    g_model,
    gan_model,
    dataset,
    path_model_plots,
    path_models_saved,
    n_epochs=epochs,
    n_batch=batch_size,
    plot_interval=1
)

print("Time:", datetime.now() - start)