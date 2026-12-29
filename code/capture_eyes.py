# -*- coding: utf-8 -*-
"""
辅助：自己采集睁眼 / 闭眼眼睛图片，供 train_eye_model.py 训练使用。
（如果能从课程配套资源或 Kaggle 拿到现成眼睛图，可跳过本脚本，直接按目录放好即可。）

用法：
    python capture_eyes.py open      # 采集睁眼
    python capture_eyes.py closed    # 采集闭眼
操作：
    对准镜头，画面里出现绿色眼睛框后，按空格保存当前帧检测到的眼睛（左右眼各一张）；
    按 q 退出。图片统一灰度 24x24，自动存到 eye_dataset/open 或 eye_dataset/closed。
"""
import os
import sys
import glob
import cv2

import config

IMG = config.IMG_SIZE


def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if mode not in ("open", "closed"):
        print("[错误] 用法: python capture_eyes.py open  或  python capture_eyes.py closed")
        return

    save_dir = os.path.join(config.EYE_DATASET_DIR, mode)
    os.makedirs(save_dir, exist_ok=True)

    face_detector = cv2.CascadeClassifier(config.FACE_CASCADE)
    left_detector = cv2.CascadeClassifier(config.LEFT_EYE_CASCADE)
    right_detector = cv2.CascadeClassifier(config.RIGHT_EYE_CASCADE)

    existing = len(glob.glob(os.path.join(save_dir, "*.jpg")))
    count = existing
    print(f"[LOG] 采集【{mode}】眼睛图，已存 {count} 张。先点一下画面窗口再操作。")

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print("[错误] 打不开摄像头，请先关闭其他占用摄像头的窗口。")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.2, 5, minSize=(50, 50))

        eye_crops = []  # 本帧检测到的眼睛灰度图

        for (x, y, w, h) in faces:
            gray_face = gray[y:y + h, x:x + w]
            left_face = gray_face[:, :int(w / 2)]
            right_face = gray_face[:, int(w / 2):]

            left_eye = left_detector.detectMultiScale(left_face, 1.1, 5, minSize=(20, 20))
            right_eye = right_detector.detectMultiScale(right_face, 1.1, 5, minSize=(20, 20))

            for ex, ey, ew, eh in left_eye:
                eye_crops.append(left_face[ey:ey + eh, ex:ex + ew])
                cv2.rectangle(frame, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (0, 255, 0), 2)
            for ex, ey, ew, eh in right_eye:
                eye_crops.append(right_face[ey:ey + eh, ex:ex + ew])
                cv2.rectangle(frame, (x + int(w / 2) + ex, y + ey),
                              (x + int(w / 2) + ex + ew, y + ey + eh), (0, 255, 0), 2)

        cv2.putText(frame, f"{mode} saved: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if not eye_crops:
            cv2.putText(frame, "no eye detected, adjust face/light", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Eye Capture - SPACE save, Q quit", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" ") and eye_crops:
            for crop in eye_crops:
                eye = cv2.resize(crop, (IMG, IMG))
                ok, buf = cv2.imencode(".jpg", eye)
                if ok:
                    count += 1
                    buf.tofile(os.path.join(save_dir, f"{mode}_{count:04d}.jpg"))
            print(f"[保存] 本帧存入 {len(eye_crops)} 张，累计 {count} 张")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[完成] {mode} 共 {count} 张 -> {save_dir}")
    print("[下一步] 两类都采够后，运行 3_训练眼睛模型.bat。")


if __name__ == "__main__":
    main()
