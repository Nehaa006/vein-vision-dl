import os
import random
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
IMG_SIZE = 256
NUM_SAMPLES = 10
SAMPLES_PER_CLASS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from model import ProperUNet

TEST_IMG_DIR = os.path.join("dataset", "test", "images")
TEST_MASK_DIR = os.path.join("dataset", "test", "masks")
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

img_transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])

# ==========================================
# 2. LOAD TRAINED MODEL WEIGHTS
# ==========================================
model = ProperUNet().to(DEVICE)
weights_path = "best_model.pth"
if not os.path.exists(weights_path):
    raise FileNotFoundError(f"❌ Weights not found at {weights_path}")

model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
model.eval()

# ==========================================
# 3. FILTER AND SELECT SAMPLES BY ANATOMY (5 TOTAL)
# ==========================================
all_files = [f for f in os.listdir(TEST_IMG_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]

forearm_files = [f for f in all_files if "forearm" in f.lower()]
back_hand_files = [f for f in all_files if "back" in f.lower() or "hand" in f.lower()]

# If names don't match, fall back to a clean pool of 5 random items
if len(forearm_files) < 3 or len(back_hand_files) < 2:
    print("⚠️ Warning: Keywords not matching. Pulling 5 random test images instead.")
    random.shuffle(all_files)
    selected_samples = all_files[:5]
    labels = [f"Sample {i+1}" for i in range(5)]
else:
    # Pull exactly 3 forearm and 2 back-of-hand images for a total of 5 samples
    selected_forearm = random.sample(forearm_files, 3)
    selected_back = random.sample(back_hand_files, 2)
    
    selected_samples = selected_forearm + selected_back
    labels = ["Forearm 1", "Forearm 2", "Forearm 3", "Forearm 4", "Forearm 5", "Back Hand 1", "Back Hand 2", "Back Hand 3", "Back Hand 4", "Back Hand 5"][:len(selected_samples)]

# ==========================================
# 4. PLOT 10-ROW GRID VISUALIZATION
# ==========================================
total_rows = len(selected_samples)
fig, axes = plt.subplots(total_rows, 3, figsize=(10, 2.8 * total_rows))

# Set main column headers on top
axes[0, 0].set_title("Input Hand Image", fontsize=12, fontweight='bold', pad=10)
axes[0, 1].set_title("Ground Truth (Target)", fontsize=12, fontweight='bold', pad=10)
axes[0, 2].set_title("Model Prediction (Ours)", fontsize=12, fontweight='bold', pad=10)

for idx, filename in enumerate(selected_samples):
    raw_img_path = os.path.join(TEST_IMG_DIR, filename)
    
    # Locate matching mask file
    base_name = os.path.splitext(filename)[0]
    true_mask_filename = None
    for ext in ['.png', '.jpg', '.jpeg']:
        if os.path.exists(os.path.join(TEST_MASK_DIR, f"{base_name}{ext}")):
            true_mask_filename = f"{base_name}{ext}"
            break
            
    if true_mask_filename is None:
        continue
        
    true_mask_path = os.path.join(TEST_MASK_DIR, true_mask_filename)
    
    # Load and process image through U-Net
    raw_image = Image.open(raw_img_path).convert("RGB")
    true_mask = Image.open(true_mask_path).convert("L")
    input_tensor = img_transform(raw_image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = (torch.sigmoid(output) > 0.5).float().squeeze().cpu().numpy()
        
    # Render row items
    axes[idx, 0].imshow(raw_image)
    axes[idx, 1].imshow(true_mask, cmap="gray")
    axes[idx, 2].imshow(pred_mask, cmap="gray")
    
    # Format axes for research paper presentation layout
    for col in range(3):
        axes[idx, col].axis("off")
        
    # Append precise structural type down the left border margin
    axes[idx, 0].text(-25, IMG_SIZE//2, labels[idx], va='center', ha='right', fontsize=10, fontweight='bold')

plt.tight_layout()
grid_save_path = os.path.join(OUTPUT_DIR, "paper_10_sample_grid.png")
plt.savefig(grid_save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"🎉 10-sample paper visualization grid saved to: {grid_save_path}")