import cv2
import numpy as np
import os
import shutil
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt

# =============================
# PATH SETUP
# =============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

template_path = os.path.join(BASE_DIR, "template.png")
pd_folder = os.path.join(PROJECT_ROOT, "PatientMeander (1)", "PatientMeander")
early_folder = os.path.join(PROJECT_ROOT, "EarlyParkinsons")

os.makedirs(early_folder, exist_ok=True)

print("Template path:", template_path)
print("PD folder:", pd_folder)
print("Early folder:", early_folder)

# =============================
# IMAGE PREPROCESSING
# =============================
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Skipping unreadable image: {img_path}")
        return None

    img = cv2.GaussianBlur(img, (5,5), 0)

    _, thresh = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return thresh


# =============================
# TREMOR ROUGHNESS DETECTION
# =============================
def compute_tremor_score(binary_mask):

    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if len(contours) == 0:
        return 0

    contour = max(contours, key=lambda x: len(x))
    contour = contour.squeeze()

    if len(contour.shape) < 2:
        return 0

    diffs = np.diff(contour, axis=0)
    angles = np.arctan2(diffs[:,1], diffs[:,0])

    angle_changes = np.diff(angles)
    angle_changes = np.mod(angle_changes + np.pi, 2*np.pi) - np.pi

    return np.std(angle_changes)


# =============================
# LOAD TEMPLATE + DISTANCE MAP
# =============================
template_mask = preprocess_image(template_path)

if template_mask is None:
    raise ValueError("Template image could not be loaded.")

distance_map = distance_transform_edt(255 - template_mask)

# =============================
# COMPUTE SCORES
# =============================
pd_scores = []
pd_images = []

for img_name in os.listdir(pd_folder):

    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(pd_folder, img_name)
    user_mask = preprocess_image(img_path)

    if user_mask is None:
        continue

    # Resize to match template
    user_mask = cv2.resize(
        user_mask,
        (template_mask.shape[1], template_mask.shape[0])
    )

    # ---------------------------
    # Deviation Score
    # ---------------------------
    user_pixels = user_mask > 0
    distances = distance_map[user_pixels]

    if len(distances) == 0:
        deviation_score = 0
    else:
        deviation_score = np.sqrt(np.mean(distances ** 2))

    # ---------------------------
    # Tremor Roughness Score
    # ---------------------------
    tremor_score = compute_tremor_score(user_mask)

    # ---------------------------
    # Combined Severity Score
    # ---------------------------
    score = deviation_score + (tremor_score * 50)

    pd_scores.append(score)
    pd_images.append((img_name, score))

# =============================
# CHECK DISTRIBUTION
# =============================
if len(pd_scores) == 0:
    raise ValueError("No valid PD images found.")

plt.hist(pd_scores, bins=20)
plt.title("PD Severity Distribution")
plt.show()

# =============================
# DEFINE THRESHOLD
# =============================
threshold = np.median(pd_scores)
print("Severity Threshold:", threshold)

# =============================
# MOVE EARLY PD IMAGES
# =============================
for img_name, score in pd_images:
    if score < threshold:
        src = os.path.join(pd_folder, img_name)
        dst = os.path.join(early_folder, img_name)

        if not os.path.exists(dst):
            shutil.move(src, dst)

print("Reclassification Complete.")