
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Define project paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CURRENT_DIR)

image_path = os.path.join(PROJECT_DIR, "images", "input.jpg")
save_folder = os.path.join(CURRENT_DIR, "results")

os.makedirs(save_folder, exist_ok=True)

# Load input image
source = cv2.imread(image_path)

if source is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Convert image to grayscale
gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)

# Extract all 8 bit planes
bit_images = []

for bit_number in range(8):
    plane = np.bitwise_and(gray, 1 << bit_number)
    plane = np.where(plane > 0, 255, 0).astype(np.uint8)

    bit_images.append(plane)

    output_name = f"bit_plane_{bit_number}.png"
    cv2.imwrite(os.path.join(save_folder, output_name), plane)

# Save original grayscale image
cv2.imwrite(os.path.join(save_folder, "original_grayscale.png"), gray)

# Display original image and all bit planes
plt.figure(figsize=(12, 10))

plt.subplot(3, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

for bit_number, plane in enumerate(bit_images):
    plt.subplot(3, 3, bit_number + 2)
    plt.imshow(plane, cmap="gray")
    plt.title(f"Bit Plane {bit_number}")
    plt.axis("off")

plt.tight_layout()
plt.show()

print("======================================")
print("ASSIGNMENT 2.4 COMPLETED SUCCESSFULLY!")
print("Technique: Bit Plane Slicing")
print("Total bit planes extracted: 8")
print("Results saved in:", save_folder)
print("======================================")
