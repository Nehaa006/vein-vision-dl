import os
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
IMG_SIZE = 256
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
# 3. DIRECT IMAGES SPECIFICATION
# ==========================================
# Hardcoded to use the confirmed forearm image
selected_file = "aug_00397.jpg"
print(f"🎯 Targeted forearm sample: {selected_file}")

raw_img_path = os.path.join(TEST_IMG_DIR, selected_file)
base_name = os.path.splitext(selected_file)[0]
true_mask_filename = f"{base_name}.png"
true_mask_path = os.path.join(TEST_MASK_DIR, true_mask_filename)

if not os.path.exists(raw_img_path):
    raise FileNotFoundError(f"❌ Could not find image at {raw_img_path}")
if not os.path.exists(true_mask_path):
    raise FileNotFoundError(f"❌ Could not find matching mask at {true_mask_path}")

# Load data
raw_image = Image.open(raw_img_path).convert("RGB")
true_mask = Image.open(true_mask_path).convert("L")
input_tensor = img_transform(raw_image).unsqueeze(0).to(DEVICE)

# Run U-Net prediction
with torch.no_grad():
    output = model(input_tensor)
    pred_mask = (torch.sigmoid(output) > 0.5).float().squeeze().cpu().numpy()

# ==========================================
# 4. PLOT VISUALIZATION WITH CLEAR LABELS
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: Input
axes[0].imshow(raw_image)
axes[0].set_title("Input Forearm Image", fontsize=14, fontweight='bold', pad=15)
axes[0].axis("off")

# Plot 2: Target
axes[1].imshow(true_mask, cmap="gray")
axes[1].set_title("Ground Truth (Target)", fontsize=14, fontweight='bold', pad=15)
axes[1].axis("off")

# Plot 3: Model Prediction
axes[2].imshow(pred_mask, cmap="gray")
axes[2].set_title("Model Prediction (Vein Extraction)", fontsize=14, fontweight='bold', pad=15)
axes[2].axis("off")

# Completely clear, uncropped layout formatting
plt.tight_layout(pad=2.0)

save_path = os.path.join(OUTPUT_DIR, "forearm_final_result.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"🎉 Crisp presentation layout successfully saved to: {save_path}")