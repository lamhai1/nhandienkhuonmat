import os
import shutil
import numpy as np
import matplotlib.pyplot as plt

# ========================
# ⚙️ Config
# ========================
data_dir = "UTKFace"   # Thư mục gốc chứa toàn bộ ảnh
output_dirs = {
    "train": "utkface_train",
    "val": "utkface_val",
    "test": "utkface_test"
}

# 5 lớp tuổi
classes = ["tre_em", "thieu_nhi", "thanh_nien", "trung_nien", "nguoi_gia"]

# Tạo thư mục train/val/test và các subfolder
for split in output_dirs.values():
    for c in classes:
        os.makedirs(os.path.join(split, c), exist_ok=True)

# ========================
# 🧩 Hàm phân lớp theo tuổi
# ========================
def get_age_class(age):
    if 0 <= age <= 10:
        return "tre_em"
    elif 11 <= age <= 16:
        return "thieu_nhi"
    elif 17 <= age <= 35:
        return "thanh_nien"
    elif 36 <= age <= 69:
        return "trung_nien"
    else:
        return "nguoi_gia"

# ========================
# 📂 Gom file theo lớp tuổi
# ========================
age_groups = {c: [] for c in classes}
for f in os.listdir(data_dir):
    if f.endswith(".jpg"):
        try:
            age = int(f.split("_")[0])
            age_class = get_age_class(age)
            age_groups[age_class].append(f)
        except:
            pass

# ========================
# ✂️ Chia theo lớp (80/10/10)
# ========================
for c, files in age_groups.items():
    np.random.shuffle(files)
    n_total = len(files)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    for f in train_files:
        shutil.copy(os.path.join(data_dir, f), os.path.join(output_dirs["train"], c, f))
    for f in val_files:
        shutil.copy(os.path.join(data_dir, f), os.path.join(output_dirs["val"], c, f))
    for f in test_files:
        shutil.copy(os.path.join(data_dir, f), os.path.join(output_dirs["test"], c, f))

# ========================
# 📊 Thống kê và vẽ biểu đồ
# ========================
counts = {"train": [], "val": [], "test": []}
print("\n📊 Thống kê số lượng ảnh mỗi lớp:")
for c in classes:
    n_train = len(os.listdir(os.path.join(output_dirs["train"], c)))
    n_val = len(os.listdir(os.path.join(output_dirs["val"], c)))
    n_test = len(os.listdir(os.path.join(output_dirs["test"], c)))
    counts["train"].append(n_train)
    counts["val"].append(n_val)
    counts["test"].append(n_test)
    print(f"{c:12s} | Train: {n_train:5d} | Val: {n_val:5d} | Test: {n_test:5d}")

# Vẽ biểu đồ
x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(10,6))
plt.bar(x - width, counts["train"], width, label="Train")
plt.bar(x, counts["val"], width, label="Val")
plt.bar(x + width, counts["test"], width, label="Test")

plt.xlabel("Lớp tuổi")
plt.ylabel("Số lượng ảnh")
plt.title("📊 Phân bố ảnh theo lớp tuổi (Train / Val / Test)")
plt.xticks(x, classes, rotation=15)
plt.legend()
plt.tight_layout()
plt.show()
