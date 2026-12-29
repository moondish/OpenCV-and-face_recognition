# -*- coding: utf-8 -*-
"""
辅助：用摄像头抓拍已知人脸照片，自动存入 known_faces/<姓名>/。
拍完后再运行 encode_faces.py 完成编码。

用法：
    python capture_faces.py zhangweijie
  （不带姓名参数则会弹窗提示输入；建议文件夹名用拼音/英文，避免中文路径）
操作：
    出现画面后，先用鼠标点一下画面窗口（让它获得焦点），再按空格拍照；
    空格 = 抓拍一张；q = 提前退出。
"""
import os
import re
import sys
import io
import glob

# 尽量把控制台输入/输出切到 UTF-8，减少中文乱码
try:
    sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
except Exception:
    pass

import cv2

import config

TOTAL = 20  # 每人最多抓拍张数
ILLEGAL = re.compile(r'[\\/:*?"<>|\s]+')


def safe_name(name):
    """去掉 Windows 文件名非法字符，避免路径出错。"""
    return ILLEGAL.sub("_", name.strip())


def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else input("请输入录入人姓名（建议拼音/英文）：")
    name = safe_name(raw)
    if not name:
        print("[错误] 姓名不能为空。")
        return
    if not all(ord(c) < 128 for c in name):
        print("[提示] 姓名含非英文字符，路径可能出现兼容问题；建议改用拼音后重新录入。")

    save_dir = os.path.join(config.KNOWN_FACES_DIR, name)
    os.makedirs(save_dir, exist_ok=True)

    # 统计已有照片，接着编号追加，避免覆盖旧图
    existing = len(glob.glob(os.path.join(save_dir, "*.jpg")))
    count = existing
    next_idx = existing + 1
    if count >= TOTAL:
        print(f"[提示] {name} 已拍满 {TOTAL} 张，无需再拍。")
        return

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print("[错误] 打不开摄像头：请先关掉其他正在使用摄像头的窗口，再重试。")
        return

    print(f"[LOG] 开始录入【{name}】，已存 {count} 张。")
    print("[LOG] 画面出现后，先鼠标点一下画面窗口，再按空格拍照；按 q 退出。")

    flash = 0  # 抓拍成功后的画面提示帧数

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[错误] 读取摄像头画面失败，请检查摄像头占用。")
            break

        display = frame.copy()
        cv2.putText(display, f"captured {count}/{TOTAL}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if flash > 0:
            cv2.putText(display, "SAVED!", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            flash -= 1

        cv2.imshow("Capture - SPACE shoot, Q quit", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and count < TOTAL:
            # imencode + tofile 写盘，兼容中文/非 ASCII 路径
            ok, buf = cv2.imencode(".jpg", frame)
            if ok:
                buf.tofile(os.path.join(save_dir, f"{name}_{next_idx}.jpg"))
                count += 1
                next_idx += 1
                flash = 10
        elif key == ord("q"):
            break

        if count >= TOTAL:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[完成] 共保存 {count} 张照片 -> {save_dir}")
    print("[下一步] 重新运行 2_人脸编码.bat 让新照片入库。")


if __name__ == "__main__":
    main()
