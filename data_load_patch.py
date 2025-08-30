import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A

class DriveDataset(Dataset):
    def __init__(self, images_path, masks_path, augment=True, img_size=(320, 320), patch_mode=True, patch_size=320):
        self.images_path = images_path
        self.masks_path = masks_path
        self.n_samples = len(images_path)
        self.augment = augment
        self.img_size = img_size
        self.patch_mode = patch_mode
        self.patch_size = patch_size

        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=20, p=0.5),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.Resize(height=img_size[0], width=img_size[1], always_apply=True),
            ], p=1.0)
        else:
            self.transform = A.Compose([
                A.Resize(height=img_size[0], width=img_size[1], always_apply=True)
            ])

    def __getitem__(self, index):
        image = cv2.imread(self.images_path[index], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {self.images_path[index]}")

        mask = cv2.imread(self.masks_path[index], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {self.masks_path[index]}")

        if self.patch_mode:
            h, w = image.shape[:2]
            if h < self.patch_size or w < self.patch_size:
                raise ValueError(f"Image size ({h}x{w}) is smaller than patch size ({self.patch_size}x{self.patch_size})")

            x = np.random.randint(0, w - self.patch_size)
            y = np.random.randint(0, h - self.patch_size)
            image_patch = image[y:y+self.patch_size, x:x+self.patch_size]
            mask_patch = mask[y:y+self.patch_size, x:x+self.patch_size]

            augmented = self.transform(image=image_patch, mask=mask_patch)
            image = augmented['image']
            mask = augmented['mask']
        else:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        image = image / 255.0
        image = np.transpose(image, (2, 0, 1))
        image = image.astype(np.float32)
        image = torch.from_numpy(image)

        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=0)
        mask = mask.astype(np.float32)
        mask = torch.from_numpy(mask)

        return image, mask

    def __len__(self):
        return self.n_samples

def get_data_loaders(train_images, train_masks, valid_images, valid_masks, batch_size=2, augment=True, patch_mode=True, patch_size=320):
    train_dataset = DriveDataset(train_images, train_masks, augment=augment, patch_mode=patch_mode, patch_size=patch_size)
    valid_dataset = DriveDataset(valid_images, valid_masks, augment=False, patch_mode=patch_mode, patch_size=patch_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, valid_loader