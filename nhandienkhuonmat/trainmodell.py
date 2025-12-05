# ==========================================================
# ✅ Age Group Classification using MobileNetV2 (Fine-tuned & Optimized)
# ==========================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ==========================
# 0. Tối ưu hiệu năng TensorFlow (đa luồng CPU)
# ==========================
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)
print("✅ TensorFlow is using multi-threaded CPU processing.")

# ==========================
# 1. Đường dẫn dữ liệu
# ==========================
BASE_DIR = r"C:\Users\lamng\Downloads\UTKFace"
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TRAIN_DIR = os.path.join(BASE_DIR, "utkface_train")
VAL_DIR = os.path.join(BASE_DIR, "utkface_val")
TEST_DIR = os.path.join(BASE_DIR, "utkface_test")

target_names = ["Tre em", "Thieu nhi", "Thanh nien", "Trung nien", "Nguoi gia"]
num_classes = len(target_names)

# ==========================
# 2. Data Augmentation
# ==========================
IMG_SIZE = (96, 96)
BATCH_SIZE = 16

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.7, 1.3],
    shear_range=0.15,
    horizontal_flip=True
).flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True
)

val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)

test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# ==========================
# 3. MobileNetV2 (Fine-tune nhẹ)
# ==========================
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(96, 96, 3))
for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers[-20:]:
    layer.trainable = True

# ==========================
# 4. Xây dựng mô hình
# ==========================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=5e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ==========================
# 5. Callback tối ưu
# ==========================
checkpoint_path = os.path.join(MODEL_DIR, "mobilenetv2_best.h5")
callbacks = [
    EarlyStopping(patience=8, monitor='val_accuracy', restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

# ==========================
# 6. Huấn luyện
# ==========================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=callbacks
)

# ==========================
# 7. Đánh giá
# ==========================
loss, acc = model.evaluate(test_gen)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# ==========================
# 8. Biểu đồ Accuracy & Loss
# ==========================
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Độ chính xác (Accuracy)")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Hàm mất mát (Loss)")
plt.legend()
plt.tight_layout()
plt.show()

# ==========================
# 9. Confusion Matrix & Báo cáo
# ==========================
y_pred = np.argmax(model.predict(test_gen), axis=1)
y_true = test_gen.classes

print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.title("Ma trận nhầm lẫn (Confusion Matrix)")
plt.xlabel("Dự đoán")
plt.ylabel("Thực tế")
plt.tight_layout()

cm_path = os.path.join(MODEL_DIR, "mobilenetv2_confusion_matrix.png")
plt.savefig(cm_path)
plt.close()
print(f"💾 Lưu Confusion Matrix tại: {cm_path}")

# ==========================
# 10. Lưu mô hình
# ==========================
save_path = os.path.join(MODEL_DIR, "mobilenetv2_finetune_final.h5")
model.save(save_path)
print(f"💾 Mô hình đã được lưu tại: {save_path}")
