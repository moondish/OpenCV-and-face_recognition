# -*- coding: utf-8 -*-
"""项目路径与常量集中配置。所有路径相对项目根目录，移动文件夹后无需修改。"""
import os

# 项目根目录（code 的上一级）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 各资源目录
CASCADE_DIR = os.path.join(BASE_DIR, "cascades")
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
EYE_DATASET_DIR = os.path.join(BASE_DIR, "eye_dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# 产物文件
ENCODINGS_PATH = os.path.join(MODEL_DIR, "encodings.pickle")
EYE_MODEL_PATH = os.path.join(MODEL_DIR, "eye_model.h5")

# Haar 级联分类器
FACE_CASCADE = os.path.join(CASCADE_DIR, "haarcascade_frontalface_alt.xml")
OPEN_EYE_CASCADE = os.path.join(CASCADE_DIR, "haarcascade_eye_tree_eyeglasses.xml")
LEFT_EYE_CASCADE = os.path.join(CASCADE_DIR, "haarcascade_lefteye_2splits.xml")
RIGHT_EYE_CASCADE = os.path.join(CASCADE_DIR, "haarcascade_righteye_2splits.xml")

# 眼睛图像尺寸（LeNet-5 输入）
IMG_SIZE = 24

# 摄像头编号（0 为默认摄像头；若画面打不开可改成 1）
CAMERA_INDEX = 0
# 摄像头采集分辨率/帧率，限制过高分辨率以降低读取与检测负担
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

# 眨眼判定：允许连续闭眼的最大帧数
MAX_CLOSED_FRAMES = 3

# 人脸身份识别阈值：当前人脸编码与库中编码的距离小于该值才算同一人（越小越严格）
FACE_TOLERANCE = 0.5

# 眼睛状态历史只保留最近 N 帧，超出即丢弃最早的帧，避免历史无限增长拖慢眨眼判定
HISTORY_LIMIT = 30

# 每隔几帧做一次人脸特征编码识别，中间帧复用上一次结果，降低 CPU 占用
RECOG_INTERVAL = 2
# 每隔几帧做一次 CNN 睁闭眼判定，中间帧沿用上次结果
EYE_INTERVAL = 2

# 人脸检测灵敏度：数值越小越容易检到（误检会略增），越大越稳
FRAME_RESIZE = 0.75      # 检测前画面缩放比例，越大脸越清晰但略增负载
FACE_SCALE_FACTOR = 1.1  # 多尺度搜索步长，越小覆盖远近越细
FACE_MIN_NEIGHBORS = 3   # 邻域票数，越小越宽松
FACE_MIN_SIZE = 30       # 最小人脸边长(像素)，后退时小脸也能检到
# 同一人脸在帧间中心位置允许的最大位移(像素)，超过则视为新出现的脸
TRACK_DIST = 70
