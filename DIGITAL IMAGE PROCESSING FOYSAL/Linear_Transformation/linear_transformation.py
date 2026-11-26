
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Correct image path
image_path = os.path.join(PROJECT_DIR, "images", "input.jpg")
result_dir = os.path.join(BASE_DIR, "results")

os.makedirs(result_dir, exist_ok=True)

# Load image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Unable to load image: {image_path}")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Find minimum and maximum intensity
minimum = np.min(gray)
maximum = np.max(gray)

# Apply contrast stretching
if maximum > minimum:
    stretched = (
        (gray.astype(np.float32) - minimum)
        * 255.0 / (maximum - minimum)
    )
    stretched = np.clip(stretched, 0, 255).astype(np.uint8)
else:
    stretched = gray.copy()

# Save output images
cv2.imwrite(os.path.join(result_dir, "original_grayscale.png"), gray)
cv2.imwrite(os.path.join(result_dir, "contrast_stretched.png"), stretched)

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(stretched, cmap="gray")
plt.title("Contrast Stretched Image")
plt.axis("off")

plt.tight_layout()
plt.show()

print("ASSIGNMENT 2.1 COMPLETED SUCCESSFULLY!")
print("Technique: Contrast Stretching")
print("Minimum intensity:", minimum)
print("Maximum intensity:", maximum)
print("Results saved in:", result_dir)
