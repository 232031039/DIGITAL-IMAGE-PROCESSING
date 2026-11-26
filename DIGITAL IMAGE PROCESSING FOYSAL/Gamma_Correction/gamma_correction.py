
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Set project paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_DIR = os.path.dirname(CURRENT_DIR)

image_path = os.path.join(MAIN_DIR, "images", "input.jpg")
output_folder = os.path.join(CURRENT_DIR, "results")

os.makedirs(output_folder, exist_ok=True)

# Read the input image
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Convert to grayscale
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Gamma correction function
def apply_gamma(image, gamma):
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return np.uint8(corrected * 255)

# Different gamma values
gamma_values = [0.5, 1.0, 2.0]
corrected_images = []

for value in gamma_values:
    result = apply_gamma(gray_img, value)
    corrected_images.append(result)

    filename = f"gamma_{value}.png"
    cv2.imwrite(os.path.join(output_folder, filename), result)

# Save original grayscale image
cv2.imwrite(
    os.path.join(output_folder, "original_grayscale.png"),
    gray_img
)

# Display all results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray_img, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

for index, value in enumerate(gamma_values):
    plt.subplot(2, 2, index + 2)
    plt.imshow(corrected_images[index], cmap="gray")
    plt.title(f"Gamma = {value}")
    plt.axis("off")

plt.tight_layout()
plt.show()

print("===================================")
print("ASSIGNMENT 2.2 COMPLETED!")
print("Technique: Gamma Correction")
print("Gamma values:", gamma_values)
print("All images saved in:", output_folder)
print("===================================")
