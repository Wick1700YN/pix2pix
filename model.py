import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from numpy import zeros, ones
from numpy.random import randint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose,
    LeakyReLU, Activation,
    Concatenate, Dropout, BatchNormalization
)

# =========================
# DISCRIMINATOR
# =========================
def define_discriminator(image_shape, lr, beta_1, alpha):

    init = RandomNormal(stddev=0.02)

    in_src = Input(shape=image_shape)
    in_tar = Input(shape=image_shape)

    merged = Concatenate()([in_src, in_tar])

    d = Conv2D(64, 4, strides=2, padding="same", kernel_initializer=init)(merged)
    d = LeakyReLU(negative_slope=alpha)(d)

    d = Conv2D(128, 4, strides=2, padding="same", kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(negative_slope=alpha)(d)

    d = Conv2D(256, 4, strides=2, padding="same", kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(negative_slope=alpha)(d)

    d = Conv2D(512, 4, strides=2, padding="same", kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(negative_slope=alpha)(d)

    d = Conv2D(1, 4, padding="same", kernel_initializer=init)(d)
    out = Activation("sigmoid")(d)

    model = Model([in_src, in_tar], out)

    opt = Adam(learning_rate=lr, beta_1=beta_1)
    model.compile(loss="binary_crossentropy", optimizer=opt)

    return model


# =========================
# GENERATOR
# =========================
def define_generator(dropout_rate, alpha, image_shape=(256, 256, 3)):

    init = RandomNormal(stddev=0.02)

    def down(x, filters):
        x = Conv2D(filters, 4, strides=2, padding="same", kernel_initializer=init)(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(negative_slope=alpha)(x)
        return x

    def up(x, skip, filters, dropout=False):
        x = Conv2DTranspose(filters, 4, strides=2, padding="same")(x)
        x = BatchNormalization()(x)
        if dropout:
            x = Dropout(dropout_rate)(x)
        x = Concatenate()([x, skip])
        x = Activation("relu")(x)
        return x

    in_img = Input(shape=image_shape)

    d1 = down(in_img, 64)
    d2 = down(d1, 128)
    d3 = down(d2, 256)
    d4 = down(d3, 512)

    b = Conv2D(512, 4, strides=2, padding="same", kernel_initializer=init)(d4)
    b = Activation("relu")(b)

    u1 = up(b, d4, 512, True)
    u2 = up(u1, d3, 256)
    u3 = up(u2, d2, 128)
    u4 = up(u3, d1, 64)

    out = Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh")(u4)

    return Model(in_img, out)


# =========================
# GAN COMBINED
# =========================
def define_gan(g_model, d_model, image_shape, lr, beta_1):

    for layer in d_model.layers:
        layer.trainable = False

    in_img = Input(shape=image_shape)

    gen_out = g_model(in_img)
    dis_out = d_model([in_img, gen_out])

    model = Model(in_img, [dis_out, gen_out])

    opt = Adam(learning_rate=lr, beta_1=beta_1)

    model.compile(
        loss=["binary_crossentropy", "mae"],
        loss_weights=[1, 100],
        optimizer=opt
    )

    return model


# =========================
# SAMPLE GENERATION
# =========================
def generate_real_samples(dataset, n_samples, patch_shape):
    trainA, trainB = dataset
    ix = randint(0, trainA.shape[0], n_samples)

    X1, X2 = trainA[ix], trainB[ix]
    y = ones((n_samples, patch_shape, patch_shape, 1))

    return [X1, X2], y


def generate_fake_samples(g_model, samples, patch_shape):
    X = g_model.predict(samples, verbose=0)
    y = zeros((X.shape[0], patch_shape, patch_shape, 1))
    return X, y


# =========================
# TRAINING LOOP (FIXED OUTPUTS + FULL LOSS PRINT)
# =========================
def train(d_model, g_model, gan_model, dataset,
          path_model_plots, path_models_saved,
          n_epochs=10, n_batch=1, plot_interval=1):

    trainA, _ = dataset
    bat_per_epo = len(trainA) // n_batch
    n_steps = bat_per_epo * n_epochs

    n_patch = d_model.output_shape[1]

    for i in range(n_steps):

        [X_realA, X_realB], y_real = generate_real_samples(dataset, n_batch, n_patch)
        X_fakeB, y_fake = generate_fake_samples(g_model, X_realA, n_patch)

        d_loss_real = d_model.train_on_batch([X_realA, X_realB], y_real)
        d_loss_fake = d_model.train_on_batch([X_realA, X_fakeB], y_fake)

        g_loss = gan_model.train_on_batch(X_realA, [y_real, X_realB])

        # FIX: g_loss is list [total, adv, L1]
        if isinstance(g_loss, (list, tuple)):
            g_total = g_loss[0]
        else:
            g_total = g_loss

        print(
            f"Step {i+1}: "
            f"d_real={d_loss_real:.3f} "
            f"d_fake={d_loss_fake:.3f} "
            f"g_total={g_total:.3f}"
        )

    print("Training complete.")