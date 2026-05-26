import os
import cv2
import numpy as np

def generate_synthetic_xray_dataset(data_dir):
    print("Generating simulated Chest X-ray dataset and lung masks...")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "masks"), exist_ok=True)
    
    np.random.seed(42)
    for i in range(50):
        # Create standard background
        img = np.full((256, 256), 30, dtype=np.uint8)
        
        # Simulate ribcage background
        cv2.circle(img, (128, 128), 110, 80, -1)
        
        # Simulate lungs (two dark lobes)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(mask, (85, 128), (35, 80), 10, 0, 360, 255, -1)
        cv2.ellipse(mask, (171, 128), (35, 80), -10, 0, 360, 255, -1)
        
        # Merge mask shapes into image with noise and low contrast
        img = cv2.bitwise_and(img, img, mask=cv2.bitwise_not(mask))
        img = cv2.add(img, cv2.bitwise_and(np.full((256, 256), 60, dtype=np.uint8), np.full((256, 256), 60, dtype=np.uint8), mask=mask))
        
        # Add random texture noise
        noise = np.random.normal(0, 8, (256, 256)).astype(np.uint8)
        img = cv2.add(img, noise)
        
        cv2.imwrite(os.path.join(data_dir, "images", f"xray_{i+1}.png"), img)
        cv2.imwrite(os.path.join(data_dir, "masks", f"xray_{i+1}_mask.png"), mask)
        
    print(f"Chest X-Ray dataset generated at {data_dir}")

if __name__ == "__main__":
    generate_synthetic_xray_dataset("./data")