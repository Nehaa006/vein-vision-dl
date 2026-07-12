import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

# Define Paths
TEST_IMG_DIR = "dataset/test/images"
TEST_MASK_DIR = "dataset/test/masks"
MODEL_PATH = "best_model.pth"

class VeinDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        img_path = os.path.join(self.image_dir, img_name)
        mask_name = os.path.splitext(img_name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        mask = (mask > 0.5).float()
        return image, mask

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class ProperUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.down1 = DoubleConv(3, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv_up1 = DoubleConv(64, 32)
        self.final_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.down1(x)
        p1 = self.pool(x1)
        x2 = self.down2(p1)
        p2 = self.pool(x2)
        b = self.down3(p2)
        u2 = self.up2(b)
        merge2 = torch.cat([u2, x2], dim=1)
        d2 = self.conv_up2(merge2)
        u1 = self.up1(d2)
        merge1 = torch.cat([u1, x1], dim=1)
        d1 = self.conv_up1(merge1)
        return self.final_conv(d1)

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔬 Running Evaluation Engine on: {device}")

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model weights file '{MODEL_PATH}' not found.")
        return

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    test_dataset = VeinDataset(TEST_IMG_DIR, TEST_MASK_DIR, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    model = ProperUNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    total_iou = 0.0
    total_dice = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_accuracy = 0.0
    smooth = 1e-6

    with torch.no_grad():
        for imgs, masks in test_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            preds = (torch.sigmoid(outputs) > 0.5).float()

            tp = (preds * masks).sum()
            fp = (preds * (1 - masks)).sum()
            fn = ((1 - preds) * masks).sum()
            tn = ((1 - preds) * (1 - masks)).sum()

            # Global Pixel Accuracy calculation
            correct_pixels = tp + tn
            total_pixels = tp + fp + fn + tn
            accuracy = correct_pixels / total_pixels
            total_accuracy += accuracy.item()

            # IoU
            intersection = tp
            union = tp + fp + fn
            iou = (intersection + smooth) / (union + smooth)
            total_iou += iou.item()

            # Dice (F1)
            dice = (2.0 * intersection + smooth) / (2.0 * intersection + fp + fn + smooth)
            total_dice += dice.item()

            # Precision
            precision = (tp + smooth) / (tp + fp + smooth)
            total_precision += precision.item()

            # Recall
            recall = (tp + smooth) / (tp + fn + smooth)
            total_recall += recall.item()

    num_batches = len(test_loader)
    
    print("\n📊 Final Test Dataset Metrics Evaluation:")
    print(f" 🔹 Overall Pixel Accuracy:     {total_accuracy / num_batches:.4f}")
    print(f" 🔹 Mean Dice Coefficient (F1): {total_dice / num_batches:.4f}")
    print(f" 🔹 Mean IoU (Jaccard Index): {total_iou / num_batches:.4f}")
    print(f" 🔹 Precision (Exactness):     {total_precision / num_batches:.4f}")
    print(f" 🔹 Recall (Sensitivity):      {total_recall / num_batches:.4f}")

if __name__ == "__main__":
    evaluate_model()