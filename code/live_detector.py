# -*- coding: utf-8 -*-
"""
步骤 3：实时人脸检测 + 身份识别 + 眨眼活体判断（主程序）。

流程：
  1. 摄像头逐帧取画面，OpenCV Haar 级联检测人脸；
  2. 对人脸提取 128 维编码，与 known_faces 录入的编码算距离，距离最近且小于阈值者为姓名；
  3. 检测眼睛：先用睁眼检测器；检测不到再分左右眼，用 CNN 判断睁/闭；
  4. 记录每人眼睛状态历史，识别到「闭-睁-闭」即判定眨眼；
  5. 只有判定眨眼成功，才在人脸框上显示姓名（照片无法通过）。

用法：
    先确保已运行 encode_faces.py（录入人脸），如需 CNN 判眼再运行 train_eye_model.py，
    然后：
    python live_detector.py
  窗口中按 q 退出。
"""
import os
import pickle
from collections import defaultdict

import cv2
import numpy as np
import face_recognition

import config


def load_eye_model():
    """加载睁眼/闭眼 CNN；模型不存在时返回 None（退化为仅用 Haar 检测）。"""
    if not os.path.exists(config.EYE_MODEL_PATH):
        print("[提示] 未找到 eye_model.h5，将仅用 Haar 级联判断眼睛，建议先运行 train_eye_model.py。")
        return None
    from tensorflow.keras.models import load_model
    return load_model(config.EYE_MODEL_PATH)


def load_encodings():
    """加载已录入的人脸编码；文件不存在时返回空字典。"""
    if not os.path.exists(config.ENCODINGS_PATH):
        print("[提示] 未找到 encodings.pickle，所有人脸将显示 Unknown，建议先运行 encode_faces.py。")
        return {"encodings": [], "names": []}
    with open(config.ENCODINGS_PATH, "rb") as f:
        return pickle.load(f)


def predict_eye(eye_gray, model):
    """截取的眼睛灰度图 -> 'open' / 'closed'。"""
    if model is None:
        return "open"
    eye = cv2.resize(eye_gray, (config.IMG_SIZE, config.IMG_SIZE)) / 255.0
    eye = eye.reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
    prob = model.predict(eye, verbose=0)[0, 0]
    return "open" if prob > 0.5 else "closed"


def is_blinking(history, max_frames):
    """在眼睛状态历史中查找 闭(1)-睁(0...)-闭(1) 模式。"""
    for i in range(max_frames):
        pattern = "1" + "0" * (i + 1) + "1"
        if pattern in history:
            return True
    return False


def append_status(history_map, name, status):
    """追加一帧眼睛状态，并只保留最近 HISTORY_LIMIT 帧，避免历史无限增长。"""
    history_map[name] += status
    if len(history_map[name]) > config.HISTORY_LIMIT:
        history_map[name] = history_map[name][-config.HISTORY_LIMIT:]


def main():
    # 级联分类器
    face_detector = cv2.CascadeClassifier(config.FACE_CASCADE)
    open_eye_detector = cv2.CascadeClassifier(config.OPEN_EYE_CASCADE)
    left_eye_detector = cv2.CascadeClassifier(config.LEFT_EYE_CASCADE)
    right_eye_detector = cv2.CascadeClassifier(config.RIGHT_EYE_CASCADE)

    data = load_encodings()
    model = load_eye_model()

    eyes_detected = defaultdict(str)
    last_eye = {}  # 每人上一次 CNN 判定的睁/闭状态，供隔帧沿用
    tracked = []  # 按人脸位置跟踪的身份：[{"cx", "cy", "name"}]，支持多人分别识别
    frame_idx = 0

    video_capture = cv2.VideoCapture(config.CAMERA_INDEX)
    if not video_capture.isOpened():
        print("[错误] 打不开摄像头，请检查摄像头占用，或在 config.py 把 CAMERA_INDEX 改成 1。")
        return
    # 启用 MJPG 压缩格式并限定分辨率/帧率，降低读取与解码负担
    video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    video_capture.set(cv2.CAP_PROP_FPS, config.CAM_FPS)
    video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("[LOG] 实时检测已启动，按窗口里的 q 退出。")

    while True:
        # BUFFERSIZE=1 已保证不积压旧帧，直接读取最新画面，不再额外丢帧
        ok, frame = video_capture.read()
        if not ok:
            print("[错误] 读取摄像头帧失败。")
            break
        frame_idx += 1

        frame = cv2.resize(frame, (0, 0), fx=config.FRAME_RESIZE, fy=config.FRAME_RESIZE)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=config.FACE_SCALE_FACTOR, minNeighbors=config.FACE_MIN_NEIGHBORS,
            minSize=(config.FACE_MIN_SIZE, config.FACE_MIN_SIZE), flags=cv2.CASCADE_SCALE_IMAGE,
        )

        prev_tracked = tracked
        tracked = []

        for (x, y, w, h) in faces:
            cx, cy = x + w // 2, y + h // 2

            # 按人脸中心位置在上一帧跟踪记录里就近匹配，沿用上次身份
            best_j, best_d = -1, config.TRACK_DIST
            for j, t in enumerate(prev_tracked):
                d = ((t["cx"] - cx) ** 2 + (t["cy"] - cy) ** 2) ** 0.5
                if d < best_d:
                    best_j, best_d = j, d
            name = prev_tracked[best_j]["name"] if best_j >= 0 else "Unknown"

            # 每隔 RECOG_INTERVAL 帧才提取编码并比对，其余帧沿用位置匹配到的身份
            if data["encodings"] and frame_idx % config.RECOG_INTERVAL == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb, [(y, x + w, y + h, x)])
                if encodings:
                    # 计算当前人脸与库中每条编码的欧氏距离，取距离最近的一条
                    face_distances = face_recognition.face_distance(
                        data["encodings"], encodings[0]
                    )
                    best_idx = int(np.argmin(face_distances))
                    if face_distances[best_idx] < config.FACE_TOLERANCE:
                        name = data["names"][best_idx]
                    else:
                        name = "Unknown"

            tracked.append({"cx": cx, "cy": cy, "name": name})

            face = frame[y:y + h, x:x + w]
            gray_face = gray[y:y + h, x:x + w]

            # 眼睛判定隔帧：只在判定帧跑眼睛 Haar 级联 + CNN，非判定帧沿用上次状态
            if frame_idx % config.EYE_INTERVAL == 0:
                # 先尝试睁眼检测器（适配戴眼镜）
                open_eyes = open_eye_detector.detectMultiScale(
                    gray_face, scaleFactor=1.1, minNeighbors=5,
                    minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE,
                )

                if len(open_eyes) == 2:
                    # 检测到两只睁开的眼睛，记为睁(1)
                    eye_status = "1"
                    last_eye[name] = eye_status
                    for (ex, ey, ew, eh) in open_eyes:
                        cv2.rectangle(face, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
                else:
                    # 分左右脸，分别用左/右眼检测器定位眼睛
                    left_face = gray_face[:, :int(w / 2)]
                    right_face = gray_face[:, int(w / 2):]
                    left_eye = left_eye_detector.detectMultiScale(
                        left_face, scaleFactor=1.1, minNeighbors=5,
                        minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE,
                    )
                    right_eye = right_eye_detector.detectMultiScale(
                        right_face, scaleFactor=1.1, minNeighbors=5,
                        minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE,
                    )

                    eye_status = "1"  # 默认睁
                    for eye_img, det in ((left_face, left_eye), (right_face, right_eye)):
                        for (ex, ey, ew, eh) in det:
                            pred = predict_eye(eye_img[ey:ey + eh, ex:ex + ew], model)
                            if pred == "closed":
                                eye_status = "0"
                    last_eye[name] = eye_status

                    color = (0, 0, 255) if eye_status == "0" else (0, 255, 0)
                    for eye_img, det in ((left_face, left_eye), (right_face, right_eye)):
                        for (ex, ey, ew, eh) in det:
                            cv2.rectangle(eye_img, (ex, ey), (ex + ew, ey + eh), color, 2)
            else:
                # 非判定帧：不跑眼睛级联，沿用上次判定结果
                eye_status = last_eye.get(name, "1")

            append_status(eyes_detected, name, eye_status)

            # 判定眨眼；眨眼成功才画人脸框并显示姓名
            if is_blinking(eyes_detected[name], config.MAX_CLOSED_FRAMES):
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                text_y = y - 15 if y - 15 > 15 else y + 15
                cv2.putText(frame, name, (x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.imshow("Face Liveness Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
