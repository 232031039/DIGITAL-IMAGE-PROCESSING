
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Set directory paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)

image_path = os.path.join(PROJECT_DIR, "images", "input.jpg")
result_folder = os.path.join(CURRENT_DIR, "results")

os.makedirs(result_folder, exist_ok=True)

# Load input image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Cannot find image: {image_path}")

# Convert image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply normal binary thresholding
threshold_value = 127

_, binary_image = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_BINARY
)

# Apply inverse binary thresholding
_, inverse_image = cv2.threshold(
    gray_image,
    threshold_value,
    255,
    cv2.THRESH_BINARY_INV
)

# Apply Otsu's thresholding
otsu_value, otsu_image = cv2.threshold(
    gray_image,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Save processed images
cv2.imwrite(os.path.join(result_folder, "grayscale.png"), gray_image)
cv2.imwrite(os.path.join(result_folder, "binary_threshold.png"), binary_image)
cv2.imwrite(os.path.join(result_folder, "inverse_threshold.png"), inverse_image)
cv2.imwrite(os.path.join(result_folder, "otsu_threshold.png"), otsu_image)

# Display the results
images = [
    ("Original Grayscale", gray_image),
    ("Binary Threshold", binary_image),
    ("Inverse Threshold", inverse_image),
    ("Otsu Threshold", otsu_image)
]

plt.figure(figsize=(12, 8))

for i, (title, result) in enumerate(images):
    plt.subplot(2, 2, i + 1)
    plt.imshow(result, cmap="gray")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()

# Display threshold information
print("======================================")
print("ASSIGNMENT 2.3 COMPLETED SUCCESSFULLY!")
print("Technique: Image Thresholding")
print("Manual threshold:", threshold_value)
print("Otsu threshold:", otsu_value)
print("Results saved in:", result_folder)
print("======================================")
