import time
import torch
import numpy as np
from glob import glob
from sklearn.metrics import accuracy_score, jaccard_score
from scipy.spatial.distance import directed_hausdorff
from tqdm import tqdm
import os
import cv2
from data_load_patch import get_data_loaders
from model_patch import AttentionUNet
from utils_patch import seeding, create_dir, epoch_time, postprocess_mask, generate_confidence_map, overlay_vessels
from loss_patch import DynamicTverskyLoss
from torch.amp import autocast, GradScaler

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
    for i in range(y_pred_np.shape[0]):
        pred_coords = np.array(np.where(y_pred_np[i] > 0)).T
        true_coords = np.array(np.where(y_true_np[i] > 0)).T
        if len(pred_coords) > 0 and len(true_coords) > 0:
            hd1 = directed_hausdorff(pred_coords, true_coords)[0]
            hd2 = directed_hausdorff(true_coords, pred_coords)[0]
            hausdorff_dist += max(hd1, hd2)
        else:
            hausdorff_dist += 0.0
    hausdorff_dist /= y_pred_np.shape[0]

    return acc, iou, dice, hausdorff_dist

def train(model, loader, optimizer, loss_fn, device):
    epoch_loss = 0.0
    epoch_acc = 0.0
    epoch_iou = 0.0
    epoch_dice = 0.0
    epoch_hausdorff = 0.0
    model.train()
    scaler = GradScaler('cuda')

    for x, y in tqdm(loader, desc="Training"):
        x = x.to(device, dtype=torch.float32)
        y = y.to(device, dtype=torch.float32)
        optimizer.zero_grad()

        with autocast('cuda'):
            y_pred = model(x)
            loss = loss_fn(y_pred, y)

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

    epoch_loss /= len(loader)
    epoch_acc /= len(loader)
    epoch_iou /= len(loader)
    epoch_dice /= len(loader)
    epoch_hausdorff /= len(loader)

    return epoch_loss, epoch_dice, epoch_iou, epoch_acc, epoch_hausdorff

def evaluate(model, loader, loss_fn, device, patch_size=320, output_dir="patch_unet/results_patch"):
    epoch_loss = 0.0
    epoch_acc = 0.0
    epoch_iou = 0.0
    epoch_dice = 0.0
    epoch_hausdorff = 0.0
    model.eval()
    create_dir(output_dir)

    with torch.no_grad():
        for idx, (x, y) in enumerate(tqdm(loader, desc="Evaluating Patch")):
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32)
            with autocast('cuda'):
                y_pred = model(x)
                loss = loss_fn(y_pred, y)

            y_pred_sigmoid = torch.sigmoid(y_pred)
            y_pred_np = y_pred_sigmoid.cpu().numpy()
            y_np = y.cpu().numpy()

            for i in range(y_pred_np.shape[0]):
                confidence_map = generate_confidence_map(y_pred_np[i])
                cv2.imwrite(os.path.join(output_dir, f"confidence_{idx}_{i}.png"), confidence_map)

            y_pred_np = (y_pred_np > 0.5).astype(np.float32)
            for i in range(y_pred_np.shape[0]):
                y_pred_np[i] = postprocess_mask(y_pred_np[i])
            y_pred_sigmoid = torch.from_numpy(y_pred_np).to(device)

            acc, iou, dice, hausdorff = compute_metrics(y_pred_sigmoid, y)

            epoch_loss += loss.item()
            epoch_acc += acc
            epoch_iou += iou
            epoch_dice += dice
            epoch_hausdorff += hausdorff

    epoch_loss /= len(loader)
    epoch_acc /= len(loader)
    epoch_iou /= len(loader)
    epoch_dice /= len(loader)
    epoch_hausdorff /= len(loader)

    return epoch_loss, epoch_dice, epoch_iou, epoch_acc, epoch_hausdorff

def evaluate_full_image(model, images_paths, masks_paths, loss_fn, device, patch_size=320, output_dir="patch_unet/results_full"):
    model.eval()
    create_dir(output_dir)
    total_loss = 0.0
    total_acc = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_hausdorff = 0.0
    num_images = len(images_paths)

    with torch.no_grad():
        for idx in tqdm(range(num_images), desc="Evaluating Full Images"):
            image = cv2.imread(images_paths[idx], cv2.IMREAD_COLOR)
            mask = cv2.imread(masks_paths[idx], cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                continue

            h, w = image.shape[:2]
            stride = patch_size // 2
            pred_map = np.zeros((h, w), dtype=np.float32)
            prob_map = np.zeros((h, w), dtype=np.float32)
            count_map = np.zeros((h, w), dtype=np.float32)

            for y_idx in range(0, h - patch_size + 1, stride):
                for x_idx in range(0, w - patch_size + 1, stride):
                    patch = image[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size]
                    patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(device)
                    with autocast('cuda'):
                        patch_pred = model(patch_tensor)
                    patch_pred_prob = torch.sigmoid(patch_pred).cpu().numpy().squeeze()
                    patch_pred = (patch_pred_prob > 0.5).astype(np.float32)
                    pred_map[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size] += patch_pred
                    prob_map[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size] += patch_pred_prob
                    count_map[y_idx:y_idx+patch_size, x_idx:x_idx+patch_size] += 1

            pred_map = np.divide(pred_map, count_map, where=count_map != 0)
            prob_map = np.divide(prob_map, count_map, where=count_map != 0)
            pred_map = (pred_map > 0.5).astype(np.float32)
            pred_map = postprocess_mask(pred_map)

            # Generate overlay visualization
            overlay_image = overlay_vessels(image, pred_map, alpha=0.5)
            cv2.imwrite(os.path.join(output_dir, f"overlay_{idx}.png"), overlay_image)

            confidence_map = generate_confidence_map(prob_map)
            cv2.imwrite(os.path.join(output_dir, f"full_confidence_{idx}.png"), confidence_map)

            mask = mask / 255.0
            mask = (mask > 0.5).astype(np.float32)
            pred_tensor = torch.from_numpy(pred_map).unsqueeze(0).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
            loss = loss_fn(pred_tensor, mask_tensor)

            pred_coords = np.array(np.where(pred_map > 0)).T
            true_coords = np.array(np.where(mask > 0)).T
            hausdorff_dist = 0.0
            if len(pred_coords) > 0 and len(true_coords) > 0:
                hd1 = directed_hausdorff(pred_coords, true_coords)[0]
                hd2 = directed_hausdorff(true_coords, pred_coords)[0]
                hausdorff_dist = max(hd1, hd2)
            else:
                hausdorff_dist = 0.0

            acc = accuracy_score(mask.flatten(), pred_map.flatten())
            iou = jaccard_score(mask.flatten(), pred_map.flatten(), zero_division=1)
            intersection = np.sum(pred_map * mask)
            union = np.sum(pred_map) + np.sum(mask) - intersection
            dice = (2 * intersection) / (union + intersection + 1e-8) if union > 0 else 1.0

            total_loss += loss.item()
            total_acc += acc
            total_iou += iou
            total_dice += dice
            total_hausdorff += hausdorff_dist

    total_loss /= num_images
    total_acc /= num_images
    total_iou /= num_images
    total_dice /= num_images
    total_hausdorff /= num_images

    return total_loss, total_dice, total_iou, total_acc, total_hausdorff

def main():
    seeding(42)
    create_dir("patch_unet/results")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 8
    num_epochs = 50
    lr = 0.0002
    checkpoint_path = "patch_unet/results/patch_unet.pth"

    base_path = "../processed_data"
    train_images = sorted(glob(os.path.join(base_path, "train", "images", "*.png")))
    train_masks = sorted(glob(os.path.join(base_path, "train", "masks", "*.png")))
    valid_images = sorted(glob(os.path.join(base_path, "final_validation", "images", "*.png")))
    valid_masks = sorted(glob(os.path.join(base_path, "final_validation", "masks", "*.png")))

    if not train_images or not train_masks or not valid_images or not valid_masks:
        raise FileNotFoundError(
            f"No files found. Check paths:\n"
            f"Train images: {len(train_images)} files\nTrain masks: {len(train_masks)} files\n"
            f"Valid images: {len(valid_images)} files\nValid masks: {len(valid_masks)} files"
        )

    if len(train_images) != len(train_masks) or len(valid_images) != len(valid_masks):
        raise ValueError(
            f"Mismatch between images and masks:\n"
            f"Train images: {len(train_images)}, Train masks: {len(train_masks)}\n"
            f"Valid images: {len(valid_images)}, Valid masks: {len(valid_masks)}"
        )

    print(f"Dataset Size: Train: {len(train_images)} - Valid: {len(valid_images)}")

    train_loader, valid_loader = get_data_loaders(
        train_images, train_masks, valid_images, valid_masks, batch_size, augment=True, patch_mode=True, patch_size=320
    )
    model = AttentionUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
    loss_fn = DynamicTverskyLoss(alpha_base=0.3, beta_base=0.7)

    best_valid_dice = 0.0
    for epoch in range(num_epochs):
        start_time = time.time()
        train_loss, train_dice, train_iou, train_acc, train_hausdorff = train(model, train_loader, optimizer, loss_fn, device)
        valid_loss, valid_dice, valid_iou, valid_acc, valid_hausdorff = evaluate(model, valid_loader, loss_fn, device)
        end_time = time.time()
        mins, secs = epoch_time(start_time, end_time)

        scheduler.step(valid_loss)

        if valid_dice > best_valid_dice:
            best_valid_dice = valid_dice
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Patch Dice improves from: {best_valid_dice:.4f} to {valid_dice:.4f}")

        print(f"Epoch: {epoch+1:02} | Epoch Time: {mins}m {secs}s")
        print(f"\tTrain Loss: {train_loss:.3f}, Train Dice: {train_dice:.3f}, Train IoU: {train_iou:.3f}, Train Acc: {train_acc:.3f}, Train Hausdorff: {train_hausdorff:.3f}")
        print(f"\tValid Loss: {valid_loss:.3f}, Valid Dice: {valid_dice:.3f}, Valid IoU: {valid_iou:.3f}, Valid Acc: {valid_acc:.3f}, Valid Hausdorff: {valid_hausdorff:.3f}")

    model.load_state_dict(torch.load(checkpoint_path))
    valid_loss, valid_dice, valid_iou, valid_acc, valid_hausdorff = evaluate_full_image(model, valid_images, valid_masks, loss_fn, device)
    print(f"Full Image Evaluation:")
    print(f"\tValid Loss: {valid_loss:.3f}, Valid Dice: {valid_dice:.3f}, Valid IoU: {valid_iou:.3f}, Valid Acc: {valid_acc:.3f}, Valid Hausdorff: {valid_hausdorff:.3f}")

if __name__ == "__main__":
    main()