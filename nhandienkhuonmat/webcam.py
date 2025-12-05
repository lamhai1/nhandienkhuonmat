import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input
import os

# ==== Config ====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_PATH = os.path.join(OUTPUT_DIR, "age_model_best.h5")  # best model
IMG_SIZE = (128, 128)

# Class labels (giống lúc train)
class_labels = ["nguoi_gia", "thanh_nien", "tre_em", "trung_nien"]

# ==== Load model (fix batch_shape error) ====
try:
    model = load_model(MODEL_PATH, compile=False)
    print("✅ Loaded model:", MODEL_PATH)
except ValueError as e:
    print("⚠️ Lỗi khi load model:", e)
    print("👉 Đang rebuild model bỏ batch_shape ...")
    old_model = load_model(MODEL_PATH, compile=False)
    inputs = Input(shape=old_model.input_shape[1:])  # bỏ batch_size
    outputs = old_model(inputs, training=False)
    model = Model(inputs, outputs)
    print("✅ Rebuilt model, dùng input không có batch_shape")

# ==== Webcam predict ====
cap = cv2.VideoCapture(0)  # 0 = webcam mặc định

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize + normalize
    img_resized = cv2.resize(frame, IMG_SIZE)
    img_array = img_resized.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array, verbose=0)
    class_idx = np.argmax(preds)
    class_name = class_labels[class_idx]
    confidence = preds[0][class_idx]

    # Hiển thị kết quả lên frame
    text = f"{class_name} ({confidence*100:.1f}%)"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.imshow("Age Classification - Webcam", frame)

    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
