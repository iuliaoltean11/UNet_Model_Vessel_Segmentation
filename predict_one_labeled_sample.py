import os
import torch
import numpy as np
import cv2
import albumentations as A
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import accuracy_score, jaccard_score
from torch.amp import autocast
from datetime import datetime
from model_patch import AttentionUNet
from utils_patch import create_dir, generate_confidence_map, overlay_vessels

import json

# 1) CONFIGURATION: Model weights, DEVICE, output directory, patch size, JSON path
STAGE1_MODEL_PATH = "patch_unet/results/patch_unet.pth"
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"
PATCH_SIZE        = 320

# 2) We want to drop everything into C:\xampp\htdocs\app\uploads\segmentation_uploads
BASE_UPLOAD_DIR   = r"C:\xampp\htdocs\app\uploads\segmentation_uploads"
JSON_FILE_PATH    = r"C:\xampp\htdocs\app\paths.json"

def compute_metrics(y_pred, y_true, threshold=0.5):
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


def compute_confidence_score(prob_map, pred_mask, entropy_weight=0.4, decided_weight=0.3, variance_weight=0.2,
                             components_weight=0.1, decided_threshold=0.95):
    # Avoid extreme values in entropy
    prob_map = np.clip(prob_map, 1e-7, 1 - 1e-7)

    # 1. Probability entropy
    entropy = - (prob_map * np.log2(prob_map) + (1 - prob_map) * np.log2(1 - prob_map))
    mean_entropy = np.mean(entropy)
    entropy_confidence = 1 - (mean_entropy / np.log2(2))

    # 2. Proportion of decided pixels
    decided_pixels = np.sum((prob_map > decided_threshold) | (prob_map < 1 - decided_threshold))
    decided_ratio = decided_pixels / prob_map.size

    # 3. Variance of probabilities in segmented areas
    segmented_probs = prob_map[pred_mask > 0.5]
    variance_score = 1.0
    if len(segmented_probs) > 0:
        variance = np.var(segmented_probs)
        variance_score = 1 - np.clip(variance / 0.25, 0, 1)

    # 4. Connected‐component consistency
    mask_uint8 = (pred_mask * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    small_components = sum(1 for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] < 50)
    components_score = 1 - np.clip(small_components / max(num_labels - 1, 1), 0, 1)

    # Combined score
    confidence = (entropy_weight * entropy_confidence +
                  decided_weight * decided_ratio +
                  variance_weight * variance_score +
                  components_weight * components_score)

    # Penalize if the image looks like a mask
    if is_mask_like_image:
        confidence *= 0.5
        print("Warning: Image appears to be a mask, confidence score penalized.")

    return np.clip(confidence, 0, 1)


def load_image(image_path):
    global is_mask_like_image
    is_mask_like_image = False
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    if image.shape[2] != 3:
        raise ValueError(f"Image must be RGB (3 channels), got shape: {image.shape}")
    if "mask" in os.path.basename(image_path).lower():
        print(f"Warning: Filename suggests it might be a mask. Proceeding anyway.")
    if np.all(image[:, :, 0] == image[:, :, 1]) and np.all(image[:, :, 0] == image[:, :, 2]):
        is_mask_like_image = True
    print(f"Loaded image: {image_path}, shape: {image.shape}")
    return image


def load_mask(mask_path):
    if mask_path and os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask: {mask_path}")
        print(f"Loaded mask: {mask_path}, shape: {mask.shape}")
        mask = (mask / 255.0 > 0.5).astype(np.float32)
        return mask
    print("No mask provided or mask file not found. Skipping metric evaluation.")
    return None


def postprocess_mask(prob_map=None, threshold=0.5):
    if prob_map is not None:
        mask = (prob_map > threshold).astype(np.float32)
    else:
        raise ValueError("prob_map must be provided for postprocessing")

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=1)

    thin_kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, thin_kernel, iterations=1)

    mask = (mask * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = 50
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0
    mask = (mask > 0).astype(np.float32)
    return mask


def evaluate_image(model, image, mask, device, patch_size=320):
    model.eval()
    h, w = image.shape[:2]
    stride = patch_size // 4
    prob_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    print(f"Generating segmentation for image of size {h}×{w} with patch size {patch_size}")
    with torch.no_grad():
        for y_idx in range(0, h - patch_size + 1, stride):
            for x_idx in range(0, w - patch_size + 1, stride):
                patch = image[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size]
                patch_tensor = torch.from_numpy(patch.transpose(2, 0, 1) / 255.0).float().unsqueeze(0).to(device)
                with autocast('cuda'):
                    patch_pred = model(patch_tensor)
                patch_pred_prob = torch.sigmoid(patch_pred).cpu().numpy().squeeze()
                prob_map[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size] += patch_pred_prob
                count_map[y_idx:y_idx + patch_size, x_idx:x_idx + patch_size] += 1

    prob_map = np.divide(prob_map, count_map, where=count_map != 0)
    pred_mask = postprocess_mask(prob_map=prob_map)
    print(f"Prediction mask generated, shape: {pred_mask.shape}")

    confidence_score = compute_confidence_score(prob_map, pred_mask)
    print(f"Confidence score: {confidence_score:.3f}")

    metrics = None
    if mask is not None:
        try:
            from loss_patch import DynamicTverskyLoss
            loss_fn = DynamicTverskyLoss(alpha_base=0.5, beta_base=0.5)
            pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).to(device)
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).to(device)
            loss = loss_fn(pred_tensor, mask_tensor)
            acc, iou, dice, hausdorff = compute_metrics(pred_mask, mask)
            metrics = {
                'loss': loss.item(),
                'dice': dice,
                'iou': iou,
                'accuracy': acc,
                'hausdorff': hausdorff
            }
            print(f"Metrics computed: {metrics}")
        except ImportError:
            print("Warning: loss_patch.py not found. Skipping metric computation.")
            metrics = None

    return pred_mask, prob_map, metrics, confidence_score


def save_outputs(pred_mask, prob_map, image, mask, metrics, confidence_score, output_dir, image_name):
    # Ensure the entire folder structure is created
    create_dir(output_dir)
    create_dir(os.path.join(output_dir, "predictions"))
    create_dir(os.path.join(output_dir, "confidence_maps"))
    create_dir(os.path.join(output_dir, "overlays"))
    create_dir(os.path.join(output_dir, "originals"))
    if mask is not None:
        create_dir(os.path.join(output_dir, "ground_truth"))

    # 1) Save the binary mask
    pred_save = (pred_mask * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "predictions", f"pred_{image_name}.png"), pred_save)
    print(f"Saved prediction: {os.path.join(output_dir, 'predictions', f'pred_{image_name}.png')}")

    # 2) Save the confidence map
    confidence_map = generate_confidence_map(prob_map)
    cv2.imwrite(os.path.join(output_dir, "confidence_maps", f"confidence_{image_name}.png"), confidence_map)
    print(f"Saved confidence map: {os.path.join(output_dir, 'confidence_maps', f'confidence_{image_name}.png')}")

    # 3) Save overlay (original + vessels in color)
    overlay = overlay_vessels(image, pred_mask, alpha=0.5)
    cv2.imwrite(os.path.join(output_dir, "overlays", f"overlay_{image_name}.png"), overlay)
    print(f"Saved overlay: {os.path.join(output_dir, 'overlays', f'overlay_{image_name}.png')}")

    # 4) Save the original image as well, for reference
    cv2.imwrite(os.path.join(output_dir, "originals", f"original_{image_name}.png"), image)
    print(f"Saved original image: {os.path.join(output_dir, 'originals', f'original_{image_name}.png')}")

    # 5) If ground‐truth mask is provided, save it
    if mask is not None:
        mask_save = (mask * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, "ground_truth", f"gt_{image_name}.png"), mask_save)
        print(f"Saved ground truth: {os.path.join(output_dir, 'ground_truth', f'gt_{image_name}.png')}")

    # 6) Write a small text file with metrics & confidence
    txt_path = os.path.join(output_dir, f"metrics_{image_name}.txt")
    with open(txt_path, 'w') as f:
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
        f.write(f"Metrics for {image_name}:\n")
        f.write(f"Confidence Score: {confidence_score:.3f}\n")
        if metrics:
            f.write(f"Loss: {metrics['loss']:.3f}\n")
            f.write(f"Dice: {metrics['dice']:.3f}\n")
            f.write(f"IoU: {metrics['iou']:.3f}\n")
            f.write(f"Accuracy: {metrics['accuracy']:.3f}\n")
            f.write(f"Hausdorff: {metrics['hausdorff']:.3f}\n")
        else:
            f.write("No ground truth provided. No evaluation metrics computed.\n")
    print(f"Saved metrics: {txt_path}")


def main():
    global is_mask_like_image
    is_mask_like_image = False

    # 1) Load the JSON file and pick the last entry
    if not os.path.exists(JSON_FILE_PATH):
        raise FileNotFoundError(f"Error: JSON file {JSON_FILE_PATH} doesn't exist!")
    with open(JSON_FILE_PATH, 'r') as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Error: No valid entries in {JSON_FILE_PATH}")

    last_entry = data[-1]
    image_path = last_entry.get('path', '')
    if not image_path or not os.path.exists(image_path):
        raise FileNotFoundError(f"Error: File {image_path} doesn't exist!")

    # We do not expect the user to supply a ground‐truth mask. So:
    mask_path = None

    # Prepare output folder
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    output_dir = os.path.join(BASE_UPLOAD_DIR, image_name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    # e.g. C:\xampp\htdocs\app\uploads\segmentation_uploads\12_RDNP_20250528_143210
    create_dir(output_dir)

    # 2) Load the model
    device = torch.device(DEVICE)
    print(f"Using device: {device}")

    if not os.path.exists(STAGE1_MODEL_PATH):
        raise FileNotFoundError(f"Stage 1 model weights not found: {STAGE1_MODEL_PATH}")

    try:
        model = AttentionUNet().to(device)
        model.load_state_dict(torch.load(STAGE1_MODEL_PATH, map_location=device))
        model.eval()
        print(f"Loaded Stage 1 model from {STAGE1_MODEL_PATH}")
    except Exception as e:
        raise RuntimeError(f"Failed to load Stage 1 model: {e}")

    # 3) Load the image
    try:
        image = load_image(image_path)
    except Exception as e:
        raise RuntimeError(f"Error loading image: {e}")

    # 4) Attempt to load a mask if you actually have one (most likely None)
    mask = None
    try:
        mask = load_mask(mask_path)
    except Exception as e:
        print(f"Warning: Could not load mask: {e}. Proceeding without metrics.")

    # 5) Run the evaluation & metrics
    try:
        pred_mask, prob_map, metrics, confidence_score = evaluate_image(model, image, mask, device, PATCH_SIZE)
    except Exception as e:
        raise RuntimeError(f"Error during evaluation: {e}")

    # 6) Save all outputs
    try:
        save_outputs(pred_mask, prob_map, image, mask, metrics, confidence_score, output_dir, image_name)
    except Exception as e:
        raise RuntimeError(f"Error saving outputs: {e}")

    # 7) Summary printout
    print(f"Segmentation completed for {image_name}. Outputs saved in {output_dir}")
    print(f"Confidence Score: {confidence_score:.3f}")
    if metrics:
        print(f"Metrics: Loss={metrics['loss']:.3f}, Dice={metrics['dice']:.3f}, "
              f"IoU={metrics['iou']:.3f}, Acc={metrics['accuracy']:.3f}, Hausdorff={metrics['hausdorff']:.3f}")
    else:
        print("No metrics computed (ground truth mask not provided).")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        exit(1)
