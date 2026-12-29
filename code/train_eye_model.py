# -*- coding: utf-8 -*-
"""
步骤 2：训练「睁眼 / 闭眼」二分类 CNN（改进版 LeNet-5）。
集成优化：
  1. 仅对训练集做数据增强，验证集保持原图；
  2. 加入 BatchNormalization 与 Dropout ；
  3. 配合 EarlyStopping、ReduceLROnPlateau、ModelCheckpoint ；
  4. 自动导出真实 Loss / Accuracy 双子图 models/train_curve.png。

用法：
    python code/train_eye_model.py
"""
import os
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D,
    AveragePooling2D,
    Flatten,
    Dense,
    BatchNormalization,
    Dropout,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)

import config


def build_model():
    model = Sequential()
    # 卷积块 1
    model.add(Conv2D(filters=6, kernel_size=(3, 3), activation="relu",
                     input_shape=(config.IMG_SIZE, config.IMG_SIZE, 1)))
    model.add(BatchNormalization())
    model.add(AveragePooling2D())

    # 卷积块 2
    model.add(Conv2D(filters=16, kernel_size=(3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(AveragePooling2D())

    # 全连接分类头
    model.add(Flatten())
    model.add(Dense(units=120, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(units=84, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(units=1, activation="sigmoid"))

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def _count_images(folder):
    return len(glob.glob(os.path.join(folder, "*.jpg"))) + \
           len(glob.glob(os.path.join(folder, "*.jpeg"))) + \
           len(glob.glob(os.path.join(folder, "*.png")))


def main():
    open_dir = os.path.join(config.EYE_DATASET_DIR, "open")
    closed_dir = os.path.join(config.EYE_DATASET_DIR, "closed")
    if not os.path.isdir(open_dir) or not os.path.isdir(closed_dir):
        print("[警告] eye_dataset 下需要有 open/ 与 closed/ 两个文件夹并放入眼睛图片。")
        return

    n_open, n_closed = _count_images(open_dir), _count_images(closed_dir)
    print(f"[LOG] 睁眼 {n_open} 张，闭眼 {n_closed} 张。")
    if n_open == 0 or n_closed == 0:
        print("[警告] open/ 与 closed/ 都需要放入图片（数量尽量均衡），否则无法训练。")
        return

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
    )
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        config.EYE_DATASET_DIR,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        color_mode="grayscale",
        class_mode="binary",
        batch_size=32,
        subset="training",
        seed=42,
    )
    val_gen = val_datagen.flow_from_directory(
        config.EYE_DATASET_DIR,
        target_size=(config.IMG_SIZE, config.IMG_SIZE),
        color_mode="grayscale",
        class_mode="binary",
        batch_size=32,
        subset="validation",
        shuffle=False,
        seed=42,
    )

    print("[LOG] 类别索引（0/1 对应）：", train_gen.class_indices)

    model = build_model()
    model.summary()

    steps_train = max(1, train_gen.n // train_gen.batch_size)
    steps_val = max(1, val_gen.n // val_gen.batch_size)

    os.makedirs(config.MODEL_DIR, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=config.EYE_MODEL_PATH,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print("[LOG] 开始训练 CNN ...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_train,
        validation_data=val_gen,
        validation_steps=steps_val,
        epochs=35,
        callbacks=callbacks,
    )

    if os.path.exists(config.EYE_MODEL_PATH):
        best_model = load_model(config.EYE_MODEL_PATH)
        val_loss, val_acc = best_model.evaluate(val_gen, steps=steps_val, verbose=0)
        print(f"[完成] 最佳模型已保存 -> {config.EYE_MODEL_PATH}")
        print(f"[最佳模型验证指标] Val Acc: {val_acc:.4f} | Val Loss: {val_loss:.4f}")
    else:
        model.save(config.EYE_MODEL_PATH)
        print(f"[完成] 模型已保存 -> {config.EYE_MODEL_PATH}")

    final_train_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]
    final_train_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]
    print(f"[末轮指标] Train Acc: {final_train_acc:.4f} | Val Acc: {final_val_acc:.4f}")
    print(f"[末轮指标] Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}")

    epochs_range = range(1, len(history.history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    ax1.plot(epochs_range, history.history["loss"], "o-", color="#d62728", label="Train Loss")
    ax1.plot(epochs_range, history.history["val_loss"], "s--", color="#ff7f0e", label="Val Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_xticks(range(1, len(epochs_range) + 1, max(1, len(epochs_range) // 10)))
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs_range, history.history["accuracy"], "o-", color="#2ca02c", label="Train Acc")
    ax2.plot(epochs_range, history.history["val_accuracy"], "s--", color="#1f77b4", label="Val Acc")
    ax2.set_title("Training & Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_xticks(range(1, len(epochs_range) + 1, max(1, len(epochs_range) // 10)))
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    curve_path = os.path.join(config.MODEL_DIR, "train_curve.png")
    plt.savefig(curve_path)
    print(f"[完成] 训练曲线已保存 -> {curve_path}")


if __name__ == "__main__":
    main()