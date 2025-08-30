import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from glob import glob
from sklearn.metrics import accuracy_score, jaccard_score
from scipy.spatial.distance import directed_hausdorff
from tqdm import tqdm
import os
import cv2
from data_load_patch import get_data_loaders
from loss_patch import DynamicTverskyLoss
from utils_patch import seeding, create_dir, epoch_time, postprocess_mask
from torch.amp import autocast, GradScaler  # Actualizat pentru API-ul nou


# Squeeze-and-Excitation Block
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# Mini-UNet with Attention
class MiniUNetAttention(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2, 2)
        self.se1 = SEBlock(16)

        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2, 2)
        self.se2 = SEBlock(32)

        self.enc3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.se3 = SEBlock(64)

        # Decoder
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.final = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e1 = self.se1(e1)
        e2 = self.pool1(e1)
        e2 = self.enc2(e2)
        e2 = self.se2(e2)
        e3 = self.pool2(e2)
        e3 = self.enc3(e3)
        e3 = self.se3(e3)

        # Decoder
        d2 = self.up2(e3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.final(d1)
        return out


def compute_metrics(y_pred, y_true, threshold=0.5):
    y_pred = (y_pred > threshold).float()
    y_true = (y_true > threshold).float()
    y_pred_flat = y_pred.cpu().numpy().flatten()
    y_true_flat = y_true.cpu().numpy().flatten()
    acc = accuracy_score(y_true_flat, y_pred_flat)
    iou = jaccard_score(y_true_flat, y_pred_flat, zero_division=1)
    intersection = np.sum(y_pred_flat * y_true_flat)
    union = np.sum(y_pred_flat) + np.sum(y_true_flat) - intersection
    dice = (2 * intersection) / (union + intersection + 1e-8) if union > 0 else 1.0
    y_pred_np = y_pred.cpu().numpy().squeeze()
    y_true_np = y_true.cpu().numpy().squeeze()
    hausdorff_dist = 0.0
    if len(y_pred_np.shape) > 2:
        for i in range(y_pred_np.shape[0]):
            pred_coords = np.array(np.where(y_pred_np[i] > 0)).T
            true_coords = np.array(np.where(y_true_np[i] > 0)).T
            if len(pred_coords) > 0 and len(true_coords) > 0:
                hd1 = directed_hausdorff(pred_coords, true_coords)[0]
                hd2 = directed_hausdorff(true_coords, pred_coords)[0]
                hausdorff_dist += max(hd1, hd2)
        hausdorff_dist /= y_pred_np.shape[0]
    else:
        pred_coords = np.array(np.where(y_pred_np > 0)).T
        true_coords = np.array(np.where(y_true_np > 0)).T
        if len(pred_coords) > 0 and len(true_coords) > 0:
            hd1 = directed_hausdorff(pred_coords, true_coords)[0]
            hd2 = directed_hausdorff(true_coords, pred_coords)[0]
            hausdorff_dist = max(hd1, hd2)
    return acc, iou, dice, hausdorff_dist


def train(model, loader, optimizer, loss_fn, device):
    scaler = GradScaler('cuda')  # Actualizat pentru API-ul nou
    epoch_loss = 0.0
    epoch_acc = 0.0
    epoch_iou = 0.0
    epoch_dice = 0.0
    epoch_hausdorff = 0.0
    num_batches = len(loader)
    model.train()

    # Bară dinamică pentru întreaga epocă
    with tqdm(total=num_batches, desc="Training Epoch", dynamic_ncols=True) as pbar:
        for i, (x, y) in enumerate(loader):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            optimizer.zero_grad()

            # Folosim mixed precision training
            with autocast('cuda'):  # Actualizat pentru API-ul nou
                y_pred = model(x)
                loss = loss_fn(y_pred, y)

            # Backward pass cu mixed precision
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            y_pred_sigmoid = torch.sigmoid(y_pred)
            acc, iou, dice, hausdorff = compute_metrics(y_pred_sigmoid, y)
            epoch_loss += loss.item()
            epoch_acc += acc
            epoch_iou += iou
            epoch_dice += dice
            epoch_hausdorff += hausdorff

            # Actualizăm bara de progres cu metricile cumulate
            pbar.set_postfix({
                'loss': f'{epoch_loss / (i + 1):.3f}',
                'dice': f'{epoch_dice / (i + 1):.3f}',
                'iou': f'{epoch_iou / (i + 1):.3f}',
                'acc': f'{epoch_acc / (i + 1):.3f}',
                'hausdorff': f'{epoch_hausdorff / (i + 1):.3f}'
            })
            pbar.update(1)

    epoch_loss /= num_batches
    epoch_acc /= num_batches
    epoch_iou /= num_batches
    epoch_dice /= num_batches
    epoch_hausdorff /= num_batches
    return epoch_loss, epoch_dice, epoch_iou, epoch_acc, epoch_hausdorff


def evaluate_full_image(model, loader, loss_fn, device, output_dir="mini_unet_attention/test_results"):
    model.eval()
    create_dir(output_dir)
    create_dir(os.path.join(output_dir, "predictions"))
    create_dir(os.path.join(output_dir, "originals"))
    create_dir(os.path.join(output_dir, "ground_truth"))

    total_loss = 0.0
    total_acc = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_hausdorff = 0.0
    num_batches = len(loader)

    image_metrics = []

    # Bară dinamică pentru evaluare
    with tqdm(total=num_batches, desc="Evaluating Epoch", dynamic_ncols=True) as pbar:
        for idx, (x, y) in enumerate(loader):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            with torch.no_grad():
                y_pred = model(x)
                y_pred_sigmoid = torch.sigmoid(y_pred)

            loss = loss_fn(y_pred, y)
            acc, iou, dice, hausdorff = compute_metrics(y_pred_sigmoid, y)

            y_pred_np = y_pred_sigmoid.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            x_np = x.detach().cpu().numpy()
            for i in range(y_pred_np.shape[0]):
                pred = (y_pred_np[i].squeeze() > 0.5).astype(np.float32)
                pred = postprocess_mask(pred)
                cv2.imwrite(os.path.join(output_dir, "predictions", f"pred_{idx}.png"), pred * 255)
                cv2.imwrite(os.path.join(output_dir, "originals", f"orig_{idx}.png"),
                            (x_np[i].transpose(1, 2, 0) * 255).astype(np.uint8))
                cv2.imwrite(os.path.join(output_dir, "ground_truth", f"gt_{idx}.png"),
                            (y_np[i].squeeze() > 0.5).astype(np.uint8) * 255)

            image_metrics.append((loss.item(), dice, iou, acc, hausdorff))
            total_loss += loss.item()
            total_acc += acc
            total_iou += iou
            total_dice += dice
            total_hausdorff += hausdorff

            pbar.set_postfix({
                'loss': f'{total_loss / (idx + 1):.3f}',
                'dice': f'{total_dice / (idx + 1):.3f}',
                'iou': f'{total_iou / (idx + 1):.3f}',
                'acc': f'{total_acc / (idx + 1):.3f}',
                'hausdorff': f'{total_hausdorff / (idx + 1):.3f}'
            })
            pbar.update(1)

    total_loss /= num_batches
    total_acc /= num_batches
    total_iou /= num_batches
    total_dice /= num_batches
    total_hausdorff /= num_batches

    with open("mini_unet_attention_test_metrics.txt", "w") as f:
        f.write("=== Mini UNet Attention Test Metrics ===\n\n")
        for idx, (loss, dice, iou, acc, hausdorff) in enumerate(image_metrics):
            f.write(f"Batch {idx}:\n")
            f.write(
                f"  Loss: {loss:.3f}, Dice: {dice:.3f}, IoU: {iou:.3f}, Acc: {acc:.3f}, Hausdorff: {hausdorff:.3f}\n")
        f.write("\nAverage Test Metrics:\n")
        f.write(
            f"  Test Loss: {total_loss:.3f}, Dice: {total_dice:.3f}, IoU: {total_iou:.3f}, Acc: {total_acc:.3f}, Hausdorff: {total_hausdorff:.3f}\n")

    print(
        f"Average Test Metrics: Loss: {total_loss:.3f}, Dice: {total_dice:.3f}, IoU: {total_iou:.3f}, Acc: {total_acc:.3f}, Hausdorff: {total_hausdorff:.3f}")
    return total_loss, total_dice, total_iou, total_acc, total_hausdorff


def save_metrics_to_txt(filename, model_name, metrics_dict):
    mode = 'a' if os.path.exists(filename) else 'w'
    with open(filename, mode) as f:
        f.write(f"\n=== {model_name} ===\n")
        for set_name, metrics in metrics_dict.items():
            f.write(f"{set_name}:\n")
            for epoch, (loss, dice, iou, acc, hausdorff) in enumerate(metrics, 1):
                f.write(
                    f"  Epoch {epoch}: Loss {loss:.3f}, Dice {dice:.3f}, IoU {iou:.3f}, Acc {acc:.3f}, Hausdorff {hausdorff:.3f}\n")


def main():
    seeding(42)
    create_dir("mini_unet_attention/results")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 4
    num_epochs = 40
    lr = 0.0002
    checkpoint_path = "mini_unet_attention/results/mini_unet_attention.pth"
    base_path = "D:/Master/Binary_Classification/Binary_Classification/UNet_Segmentation/processed_data"

    train_images = sorted(glob(os.path.join(base_path, "train", "images", "*.png")))
    train_masks = sorted(glob(os.path.join(base_path, "train", "masks", "*.png")))
    valid_images = sorted(glob(os.path.join(base_path, "final_validation", "images", "*.png")))
    valid_masks = sorted(glob(os.path.join(base_path, "final_validation", "masks", "*.png")))
    if not train_images or not train_masks or not valid_images or not valid_masks:
        raise FileNotFoundError("Check data paths")
    print(f"Dataset Size: Train: {len(train_images)} - Valid: {len(valid_images)}")

    train_loader, valid_loader = get_data_loaders(
        train_images, train_masks, valid_images, valid_masks, batch_size, augment=False, patch_mode=True, patch_size=320
    )

    model = MiniUNetAttention().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    loss_fn = DynamicTverskyLoss(alpha_base=0.3, beta_base=0.9)
    metrics = {"train": [], "valid": []}
    best_valid_dice = 0.0

    for epoch in range(num_epochs):
        start_time = time.time()
        train_loss, train_dice, train_iou, train_acc, train_hausdorff = train(model, train_loader, optimizer, loss_fn,
                                                                              device)
        valid_loss, valid_dice, valid_iou, valid_acc, valid_hausdorff = evaluate_full_image(model, valid_loader,
                                                                                            loss_fn, device)
        end_time = time.time()
        mins, secs = epoch_time(start_time, end_time)
        scheduler.step(valid_loss)
        metrics["train"].append((train_loss, train_dice, train_iou, train_acc, train_hausdorff))
        metrics["valid"].append((valid_loss, valid_dice, valid_iou, valid_acc, valid_hausdorff))
        if valid_dice > best_valid_dice:
            best_valid_dice = valid_dice
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Mini UNet Attention Dice improves from: {best_valid_dice:.4f} to {valid_dice:.4f}")
        print(f"Epoch: {epoch + 1:02} | Epoch Time: {mins}m {secs}s")
        print(
            f"\tTrain Loss: {train_loss:.3f}, Dice: {train_dice:.3f}, IoU: {train_iou:.3f}, Acc: {train_acc:.3f}, Hausdorff: {train_hausdorff:.3f}")
        print(
            f"\tValid Loss: {valid_loss:.3f}, Dice: {valid_dice:.3f}, IoU: {valid_iou:.3f}, Acc: {valid_acc:.3f}, Hausdorff: {valid_hausdorff:.3f}")

    save_metrics_to_txt("mini_unet_attention_metrics_summary.txt", "Mini UNet Attention", metrics)
    return metrics


if __name__ == "__main__":
    main()