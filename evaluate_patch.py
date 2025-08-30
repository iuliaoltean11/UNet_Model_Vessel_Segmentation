import os
import torch
import numpy as np
from glob import glob
from sklearn.metrics import accuracy_score, jaccard_score
from scipy.spatial.distance import directed_hausdorff
from tqdm import tqdm
import cv2
import pandas as pd
from torch.amp import autocast
from model_patch import AttentionUNet
from utils_patch import create_dir, generate_confidence_map, overlay_vessels
from loss_patch import DynamicTverskyLoss


def compute_metrics_per_image(y_pred, y_true, threshold=0.5):
    y_pred = (y_pred > threshold).astype(np.float32)
    y_true = (y_true > threshold).astype(np.float32)
    y_pred_flat = y_pred.flatten()
    y_true_flat = y_true.flatten()

    acc = accuracy_score(y_true_flat, y_pred_flat)
    iou = jaccard_score(y_true_flat, y_pred_flat, zero_division=1)
    intersection = np.sum(y_pred_flat * y_true_flat)
    union = np.sum(y_pred_flat) + np.sum(y_true_flat) - intersection
    dice = (2 * intersection) / (union + intersection + 1e-8) if union > 0 else 1.0

    pred_coords = np.array(np.where(y_pred > 0)).T
    true_coords = np.array(np.where(y_true > 0)).T
    hausdorff_dist = 0.0
    if len(pred_coords) > 0 and len(true_coords) > 0:
        hd1 = directed_hausdorff(pred_coords, true_coords)[0]
        hd2 = directed_hausdorff(true_coords, pred_coords)[0]
        hausdorff_dist = max(hd1, hd2)

    return acc, iou, dice, hausdorff_dist


def postprocess_mask(mask, prob_map=None):
    if prob_map is not None:
        mask = (prob_map > 0.5).astype(np.float32)

    # Dilatare și eroziune
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)  # Reverted to 2 iterations
    mask = cv2.erode(mask, kernel, iterations=1)

    # Additional erosion to thin vessels
    thin_kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, thin_kernel, iterations=1)

    # Elimină componentele conectate mici (zgomot)
    mask = (mask * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = 50  # Reverted to 50 to remove more noise
    for i in range(1, num_labels):  # Începem de la 1 pentru a sări fundalul
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    mask = (mask > 0).astype(np.float32)
    return mask


def load_data(path, set_name="test"):
    img_formats = ["*.JPG", "*.jpg", "*.png"]
    mask_formats = ["*.tif", "*.png"]

    img_paths = []
    for fmt in img_formats:
        img_paths.extend(sorted(glob(os.path.join(path, set_name, "images", fmt))))

    mask_paths = []
    for fmt in mask_formats:
        mask_paths.extend(sorted(glob(os.path.join(path, set_name, "masks", fmt))))

    print(f"Found {len(img_paths)} {set_name} images: {img_paths[:5]}...")
    print(f"Found {len(mask_paths)} {set_name} masks: {mask_paths[:5]}...")

    pairs = []
    img_dict = {os.path.basename(img).split(".")[0].replace("_mask", ""): img for img in img_paths}
    mask_dict = {os.path.basename(mask).split(".")[0].replace("_mask", ""): mask for mask in mask_paths}

    for img_name in img_dict:
        if img_name in mask_dict:
            pairs.append((img_dict[img_name], mask_dict[img_name]))
        else:
            print(f"Warning: No mask found for {set_name} image {img_name}")

    img_paths = [pair[0] for pair in pairs]
    mask_paths = [pair[1] for pair in pairs]

    return img_paths, mask_paths


def evaluate_test_images(model, images_paths, masks_paths, loss_fn, device, patch_size=320, output_dir="result"):
    model.eval()
    create_dir(output_dir)
    create_dir(os.path.join(output_dir, "predictions"))
    create_dir(os.path.join(output_dir, "confidence_maps"))
    create_dir(os.path.join(output_dir, "originals"))
    create_dir(os.path.join(output_dir, "ground_truth"))
    create_dir(os.path.join(output_dir, "overlays"))

    total_patch_loss = 0.0
    total_patch_acc = 0.0
    total_patch_iou = 0.0
    total_patch_dice = 0.0
    total_patch_hausdorff = 0.0
    total_full_loss = 0.0
    total_full_acc = 0.0
    total_full_iou = 0.0
    total_full_dice = 0.0
    total_full_hausdorff = 0.0
    num_images = len(images_paths)

    patch_metrics_list = []
    image_metrics_list = []
    full_image_metrics_list = []

    with torch.no_grad():
        for idx in tqdm(range(num_images), desc="Evaluating Test Images"):
            # Load the image and mask
            image = cv2.imread(images_paths[idx], cv2.IMREAD_COLOR)
            mask = cv2.imread(masks_paths[idx], cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                print(f"Failed to load image or mask at index {idx}: {images_paths[idx]}")
                continue

            h, w = image.shape[:2]
            stride_patch = patch_size // 2  # Overlapping patches for patch evaluation
            stride_full = patch_size // 4  # More overlap for full image evaluation
            patch_metrics = []

            # Patch-based evaluation with overlap
            patch_count = 0
            for y_idx in range(0, h - patch_size + 1, stride_patch):
                for x_idx in range(0, w - patch_size + 1, stride_patch):
                    patch = image[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size]
                    patch_mask = mask[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size]
                    patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(device)
                    patch_mask_tensor = torch.from_numpy((patch_mask / 255.0 > 0.5).astype(np.float32)).unsqueeze(
                        0).unsqueeze(0).to(device)

                    with autocast('cuda'):
                        patch_pred = model(patch_tensor)
                        loss = loss_fn(patch_pred, patch_mask_tensor)

                    patch_pred_prob = torch.sigmoid(patch_pred).cpu().numpy().squeeze()
                    patch_pred = postprocess_mask(None, patch_pred_prob)

                    acc, iou, dice, hausdorff = compute_metrics_per_image(patch_pred, patch_mask / 255.0)
                    patch_metrics.append({
                        "image_idx": idx,
                        "patch_y": y_idx,
                        "patch_x": x_idx,
                        "loss": loss.item(),
                        "dice": dice,
                        "iou": iou,
                        "accuracy": acc,
                        "hausdorff": hausdorff
                    })

                    total_patch_loss += loss.item()
                    total_patch_acc += acc
                    total_patch_iou += iou
                    total_patch_dice += dice
                    total_patch_hausdorff += hausdorff
                    patch_count += 1

            # Average patch metrics for this image
            patch_metrics_df = pd.DataFrame(patch_metrics)
            avg_patch_loss = patch_metrics_df["loss"].mean()
            avg_patch_dice = patch_metrics_df["dice"].mean()
            avg_patch_iou = patch_metrics_df["iou"].mean()
            avg_patch_acc = patch_metrics_df["accuracy"].mean()
            avg_patch_hausdorff = patch_metrics_df["hausdorff"].mean()

            image_metrics_list.append({
                "image_idx": idx,
                "image_path": images_paths[idx],
                "loss": avg_patch_loss,
                "dice": avg_patch_dice,
                "iou": avg_patch_iou,
                "accuracy": avg_patch_acc,
                "hausdorff": avg_patch_hausdorff
            })

            patch_metrics_list.extend(patch_metrics)

            # Full image evaluation
            pred_map = np.zeros((h, w), dtype=np.float32)
            prob_map = np.zeros((h, w), dtype=np.float32)
            count_map = np.zeros((h, w), dtype=np.float32)

            for y_idx in range(0, h - patch_size + 1, stride_full):
                for x_idx in range(0, w - patch_size + 1, stride_full):
                    patch = image[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size]
                    patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(device)
                    with autocast('cuda'):
                        patch_pred = model(patch_tensor)
                    patch_pred_prob = torch.sigmoid(patch_pred).cpu().numpy().squeeze()

                    pred_map[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size] += patch_pred_prob
                    count_map[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size] += 1

            # Normalize predictions and probabilities
            pred_map = np.divide(pred_map, count_map, where=count_map != 0)
            prob_map = pred_map
            pred_map = postprocess_mask(None, prob_map)

            # Generate confidence map
            confidence_map = generate_confidence_map(prob_map)
            cv2.imwrite(os.path.join(output_dir, "confidence_maps", f"confidence_{idx}.png"), confidence_map)

            # Save the prediction
            pred_map_save = (pred_map * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_dir, "predictions", f"pred_{idx}.png"), pred_map_save)

            # Save the original image and ground truth
            cv2.imwrite(os.path.join(output_dir, "originals", f"original_{idx}.png"), image)
            mask_save = (mask > 127).astype(np.uint8) * 255
            cv2.imwrite(os.path.join(output_dir, "ground_truth", f"gt_{idx}.png"), mask_save)

            # Create an overlay of the prediction on the original image
            overlay = overlay_vessels(image, pred_map, alpha=0.5)
            cv2.imwrite(os.path.join(output_dir, "overlays", f"overlay_{idx}.png"), overlay)

            # Compute full image metrics
            mask = mask / 255.0
            mask = (mask > 0.5).astype(np.float32)
            pred_tensor = torch.from_numpy(pred_map).unsqueeze(0).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
            full_loss = loss_fn(pred_tensor, mask_tensor)

            full_acc, full_iou, full_dice, full_hausdorff = compute_metrics_per_image(pred_map, mask)

            total_full_loss += full_loss.item()
            total_full_acc += full_acc
            total_full_iou += full_iou
            total_full_dice += full_dice
            total_full_hausdorff += full_hausdorff

            full_image_metrics_list.append({
                "image_idx": idx,
                "image_path": images_paths[idx],
                "loss": full_loss.item(),
                "dice": full_dice,
                "iou": full_iou,
                "accuracy": full_acc,
                "hausdorff": full_hausdorff
            })

            # Display metrics for this image (patch-based and full image)
            print(f"Image {idx} ({os.path.basename(images_paths[idx])}):")
            print(f"\tPatch-Based Metrics:")
            print(
                f"\t\tLoss: {avg_patch_loss:.3f}, Dice: {avg_patch_dice:.3f}, IoU: {avg_patch_iou:.3f}, Acc: {avg_patch_acc:.3f}, Hausdorff: {avg_patch_hausdorff:.3f}")
            print(f"\tFull Image Metrics:")
            print(
                f"\t\tLoss: {full_loss.item():.3f}, Dice: {full_dice:.3f}, IoU: {full_iou:.3f}, Acc: {full_acc:.3f}, Hausdorff: {full_hausdorff:.3f}")

    # Compute averages for patch-based evaluation
    total_patch_count = len(patch_metrics_list)
    total_patch_loss /= total_patch_count
    total_patch_acc /= total_patch_count
    total_patch_iou /= total_patch_count
    total_patch_dice /= total_patch_count
    total_patch_hausdorff /= total_patch_count

    # Compute averages for full image evaluation
    total_full_loss /= num_images
    total_full_acc /= num_images
    total_full_iou /= num_images
    total_full_dice /= num_images
    total_full_hausdorff /= num_images

    print("\nAverage Patch-Based Test Metrics:")
    print(
        f"\tTest Loss: {total_patch_loss:.3f}, Test Dice: {total_patch_dice:.3f}, Test IoU: {total_patch_iou:.3f}, Test Acc: {total_patch_acc:.3f}, Test Hausdorff: {total_patch_hausdorff:.3f}")
    print("\nAverage Full Image Test Metrics:")
    print(
        f"\tTest Loss: {total_full_loss:.3f}, Test Dice: {total_full_dice:.3f}, Test IoU: {total_full_iou:.3f}, Test Acc: {total_full_acc:.3f}, Test Hausdorff: {total_full_hausdorff:.3f}")

    # Save metrics to CSV files
    patch_metrics_df = pd.DataFrame(patch_metrics_list)
    patch_metrics_df.to_csv(os.path.join(output_dir, "patch_metrics.csv"), index=False)
    print(f"Metrics per patch saved to {os.path.join(output_dir, 'patch_metrics.csv')}")

    image_metrics_df = pd.DataFrame(image_metrics_list)
    image_metrics_df.to_csv(os.path.join(output_dir, "image_patch_metrics.csv"), index=False)
    print(f"Patch-based metrics per image saved to {os.path.join(output_dir, 'image_patch_metrics.csv')}")

    full_image_metrics_df = pd.DataFrame(full_image_metrics_list)
    full_image_metrics_df.to_csv(os.path.join(output_dir, "full_image_metrics.csv"), index=False)
    print(f"Full image metrics per image saved to {os.path.join(output_dir, 'full_image_metrics.csv')}")

    return (total_patch_loss, total_patch_dice, total_patch_iou, total_patch_acc, total_patch_hausdorff), \
        (total_full_loss, total_full_dice, total_full_iou, total_full_acc, total_full_hausdorff)


def main():
    # Configurations
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_path = "patch_unet/results/patch_unet.pth"
    data_path = "D:/Master/Binary_Classification/Binary_Classification/UNet_Segmentation/processed_data"
    output_dir = "result"

    # Load the model
    model = AttentionUNet().to(device)
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()

    # Initialize the loss function
    loss_fn = DynamicTverskyLoss(alpha_base=0.3, beta_base=0.7)

    # Load test data
    test_images, test_masks = load_data(data_path, set_name="test")
    print(f"Test images: {len(test_images)}, Test masks: {len(test_masks)}")

    # Evaluate the test images
    evaluate_test_images(model, test_images, test_masks, loss_fn, device, output_dir=output_dir)


if __name__ == "__main__":
    main()