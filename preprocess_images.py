import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
from PIL import Image

# Dezactivează actualizările albumentations (dacă este necesar)
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

# Dimensiunea de procesare
PROCESS_SIZE = (320, 320)

# Creează directoare dacă nu există
def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Încarcă imaginile și măștile pentru setul specificat
def load_data(path, set_name):
    """
    Încarcă imaginile și măștile pentru setul specificat.

    Args:
        path (str): Calea către directorul rădăcină al setului de date.
        set_name (str): Numele setului de date ("final_validation", "test", sau "train").

    Returns:
        tuple: Liste cu căile imaginilor și măștilor.
    """
    if set_name not in ["final_validation", "test", "train"]:
        raise ValueError(f"This script processes only 'final_validation', 'test', or 'train' sets, but '{set_name}' was provided.")

    # Formatele suportate pentru imagini și măști
    img_formats = ["*.JPG", "*.jpg", "*.png", "*.tif", "*.jpeg"]
    if set_name == "final_validation":
        mask_formats = ["*.tif", "*.png"]
    elif set_name == "test":
        mask_formats = ["*.gif", "*.png"]
    else:  # train
        mask_formats = ["*.gif", "*.png"]

    img_paths = []
    for fmt in img_formats:
        img_paths.extend(sorted(glob(os.path.join(path, set_name, "images", fmt))))

    mask_paths = []
    # Folosim "masks" pentru toate seturile, inclusiv train
    mask_dir = "masks"
    for fmt in mask_formats:
        mask_paths.extend(sorted(glob(os.path.join(path, set_name, mask_dir, fmt))))

    print(f"Found {len(img_paths)} {set_name} images: {img_paths}")
    print(f"Found {len(mask_paths)} {set_name} masks: {mask_paths}")

    pairs = []
    img_dict = {os.path.basename(img).split(".")[0].replace("_mask", ""): img for img in img_paths}
    mask_dict = {os.path.basename(mask).split(".")[0].replace("_mask", ""): mask for mask in mask_paths}

    print(f"Image keys: {list(img_dict.keys())}")
    print(f"Mask keys: {list(mask_dict.keys())}")

    for img_name in img_dict:
        if img_name in mask_dict:
            pairs.append((img_dict[img_name], mask_dict[img_name]))
        else:
            print(f"Warning: No mask found for {set_name} image {img_name}")

    img_paths = [pair[0] for pair in pairs]
    mask_paths = [pair[1] for pair in pairs]

    return img_paths, mask_paths

# Redimensionează imaginea la dimensiunea specificată
def resize_image(img):
    """
    Redimensionează imaginea la dimensiunea specificată.

    Args:
        img (numpy.ndarray): Imaginea de intrare.

    Returns:
        numpy.ndarray: Imaginea redimensionată.
    """
    return cv2.resize(img, PROCESS_SIZE, interpolation=cv2.INTER_LINEAR)

# Îmbunătățește contrastul imaginii
def clahe_image(image):
    """
    Îmbunătățește contrastul imaginii folosind spațiul de culoare LAB și o mască.

    Args:
        image (numpy.ndarray): Imaginea de intrare în format BGR.

    Returns:
        numpy.ndarray: Imaginea cu contrast îmbunătățit.
    """
    image = np.uint8(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab_planes = list(cv2.split(lab))
    clahe = cv2.createCLAHE(clipLimit=7.0, tileGridSize=(8, 8))
    lab_planes[0] = clahe.apply(lab_planes[0])
    lab = cv2.merge(lab_planes)
    clahe_image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    med_blur = cv2.medianBlur(clahe_image, ksize=3)
    back_ground = cv2.medianBlur(clahe_image, ksize=35)
    mask = cv2.addWeighted(med_blur, 1, back_ground, -1, 255)
    final_image = cv2.bitwise_and(mask, med_blur)
    return final_image

# Preprocesează imaginile și măștile
def preprocess_data(images, masks, save_path_images, save_path_masks, size=PROCESS_SIZE):
    """
    Preprocesează imaginile și măștile și le salvează în directoarele specificate.

    Args:
        images (list): Lista cu căile imaginilor.
        masks (list): Lista cu căile măștilor.
        save_path_images (str): Calea unde se vor salva imaginile preprocesate.
        save_path_masks (str): Calea unde se vor salva măștile preprocesate.
        size (tuple): Dimensiunea la care se redimensionează imaginile și măștile.
    """
    create_dir(save_path_images)
    create_dir(save_path_masks)

    for idx, (img_path, mask_path) in tqdm(enumerate(zip(images, masks)), total=len(images)):
        name = os.path.basename(img_path).split(".")[0]

        # Citește imaginea (.tif, .png, .jpg, .jpeg)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Failed to load image with cv2: {img_path}")
            continue

        # Aplică preprocesarea
        img_processed = resize_image(img)
        img_processed = clahe_image(img_processed)

        # Citește masca (.gif, .tif, .png)
        if mask_path.endswith((".gif", ".tif")):
            mask = Image.open(mask_path)
            # Convertim în grayscale
            if mask.mode != 'L':  # Dacă nu este deja grayscale
                mask = mask.convert('L')
            mask = np.array(mask, dtype=np.uint8)
        elif mask_path.endswith(".png"):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            print(f"Unsupported mask format: {mask_path}")
            continue

        if mask is None:
            print(f"Failed to load mask: {mask_path}")
            continue

        # Binarizează masca (0 sau 255)
        mask = (mask > 127).astype(np.uint8) * 255

        # Redimensionează masca
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

        # Salvează imaginea și masca
        image_path = os.path.join(save_path_images, f"{name}.png")
        mask_path = os.path.join(save_path_masks, f"{name}.png")

        cv2.imwrite(image_path, img_processed)
        cv2.imwrite(mask_path, mask)

if __name__ == "__main__":
    np.random.seed(42)

    # Calea către setul de date
    data_path = "C:/Dataset/Segmentare/"

    # Procesează setul final_validation
    print("Processing final_validation set...")
    valid_img, valid_mask = load_data(data_path, "final_validation")
    print(f"Validation images: {len(valid_img)}, Validation masks: {len(valid_mask)}")
    create_dir("processed_images/final_validation/images")
    create_dir("processed_images/final_validation/masks")
    preprocess_data(
        valid_img, valid_mask,
        save_path_images="processed_images/final_validation/images/",
        save_path_masks="processed_images/final_validation/masks/"
    )

    # Procesează setul test
    print("\nProcessing test set...")
    test_img, test_mask = load_data(data_path, "test")
    print(f"Test images: {len(test_img)}, Test masks: {len(test_mask)}")
    create_dir("processed_images/test/images")
    create_dir("processed_images/test/masks")
    preprocess_data(
        test_img, test_mask,
        save_path_images="processed_images/test/images/",
        save_path_masks="processed_images/test/masks/"
    )

    # Procesează setul train
    print("\nProcessing train set...")
    train_img, train_mask = load_data(data_path, "train")
    print(f"Train images: {len(train_img)}, Train masks: {len(train_mask)}")
    create_dir("processed_images/train/images")
    create_dir("processed_images/train/masks")
    preprocess_data(
        train_img, train_mask,
        save_path_images="processed_images/train/images/",
        save_path_masks="processed_images/train/masks/"
    )