import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import custom_object_scope
from tensorflow.keras.mixed_precision import Policy
from tkinter import Tk, filedialog

# --- Load model ---
with custom_object_scope({'DTypePolicy': Policy}):
    model = load_model("output/age_model_best.h5", compile=False)

print("✅ Model loaded thành công!")

# --- Mapping class → tuổi đại diện ---
class_to_age = {
    "0-2": 1,
    "4-6": 5,
    "8-12": 10,
    "15-20": 18,
    "21-30": 25,
    "31-40": 35,
    "41-50": 45,
    "51-60": 55,
    "61-70": 65,
    "71-80": 75,
    "81-116": 90
}

# --- Tiền xử lý ảnh ---
def preprocess_image(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# --- Chọn file ảnh bằng hộp thoại ---
Tk().withdraw()  # ẩn cửa sổ Tkinter
image_path = filedialog.askopenfilename(
    title="Chọn ảnh test",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

if image_path:
    img = cv2.imread(image_path)
    img_input = preprocess_image(img)
    pred = model.predict(img_input)
    pred_class_idx = np.argmax(pred[0])

    # Lấy label class
    class_labels = list(class_to_age.keys())
    pred_class_label = class_labels[pred_class_idx]

    # Lấy tuổi gần đúng
    age_estimate = class_to_age[pred_class_label]

    print(f"📷 Dự đoán: {age_estimate} tuổi ({pred_class_label})")

    cv2.putText(img, f"Tuoi: {age_estimate}", (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Age Prediction", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("❌ Bạn chưa chọn ảnh nào.")
