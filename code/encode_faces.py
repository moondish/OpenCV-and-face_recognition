# -*- coding: utf-8 -*-
"""
步骤 1：已知人脸数据集编码。
扫描 known_faces/<姓名>/ 下的图片，用 face_recognition 提取 128 维特征向量，
连同姓名保存到 models/encodings.pickle，供主程序比对身份。

用法：
    python encode_faces.py
"""
import os
import glob
import pickle
import numpy as np
import cv2
import face_recognition
from tqdm import tqdm

import config


def process_and_encode(images):
    known_encodings = []
    known_names = []
    print("[LOG] 正在编码人脸数据集 ...")

    for image_path in tqdm(images):
        # 用 fromfile+imdecode 读图，兼容中文/非 ASCII 路径（imread 不支持）
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print("[警告] 无法读取:", image_path)
            continue
        # BGR -> RGB（face_recognition 使用 RGB）
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # HOG 方法检测人脸位置
        boxes = face_recognition.face_locations(image, model="hog")
        if len(boxes) == 0:
            continue

        # 编码为 128 维向量
        encodings = face_recognition.face_encodings(image, boxes)
        if len(encodings) > 0:
            # 姓名取图片所在文件夹名
            name = os.path.basename(os.path.dirname(image_path))
            known_encodings.append(encodings[0])
            known_names.append(name)

    return {"encodings": known_encodings, "names": known_names}


def main():
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        images += glob.glob(os.path.join(config.KNOWN_FACES_DIR, "**", ext), recursive=True)

    if not images:
        print("[警告] known_faces 目录下还没有图片。请按 known_faces/<姓名>/照片.jpg 放好后再运行。")
        return

    data = process_and_encode(images)

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    with open(config.ENCODINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print(f"[完成] 共编码 {len(data['names'])} 张人脸 -> {config.ENCODINGS_PATH}")
    print("[完成] 已录入的人物：", sorted(set(data["names"])))


if __name__ == "__main__":
    main()
