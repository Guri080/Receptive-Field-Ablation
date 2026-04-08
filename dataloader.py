import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2
import functools
from tqdm import tqdm

class LandCoverDataset(Dataset):
    def __init__(self, image_dir, mask_dir, split_file, patch_size=512, transform=None):
        self.image_dir  = image_dir
        self.mask_dir   = mask_dir
        self.patch_size = patch_size
        self.transform  = transform

        with open(split_file) as f:
            all_patch_ids = [line.strip() for line in f.readlines()]

        self.patch_ids = self._filter_valid_patches(all_patch_ids)
        print(f"=> {len(all_patch_ids)} total, {len(self.patch_ids)} valid patches")

        # preload all tifs into memory once at startup
        print("=> Caching tifs into memory...")
        self.image_cache = {}
        self.mask_cache  = {}
        unique_images = set(p.rsplit('_', 1)[0] for p in self.patch_ids)
        for name in tqdm(unique_images, desc='caching'):
            self.image_cache[name] = np.array(
                Image.open(os.path.join(self.image_dir, f"{name}.tif"))
            )
            self.mask_cache[name] = np.array(
                Image.open(os.path.join(self.mask_dir, f"{name}.tif"))
            )
        print("=> Caching done.")

    def __getitem__(self, idx):
        patch_id   = self.patch_ids[idx]
        image_name, patch_idx = patch_id.rsplit('_', 1)
        patch_idx  = int(patch_idx)

        # use cache instead of loading from disk
        image = self.image_cache[image_name]
        mask  = self.mask_cache[image_name]

        img_patch, mask_patch = self._get_patch(image, mask, patch_idx)

        if self.transform:
            augmented  = self.transform(image=img_patch, mask=mask_patch)
            img_patch  = augmented['image']
            mask_patch = augmented['mask'].long()

        return img_patch, mask_patch

    def __len__(self):
        return len(self.patch_ids)

    def _get_patch(self, image, mask, patch_idx):
        H, W  = image.shape[:2]
        cols  = W // self.patch_size
        row   = patch_idx // cols
        col   = patch_idx  % cols
        y     = row * self.patch_size
        x     = col * self.patch_size
        return (
            image[y:y+self.patch_size, x:x+self.patch_size].copy(),
            mask [y:y+self.patch_size, x:x+self.patch_size].copy()
        )

    def _filter_valid_patches(self, patch_ids):
        valid = []
        unique_images = set(p.rsplit('_', 1)[0] for p in patch_ids)
        image_dims = {}
    
        print("=> Checking patch validity...")
        for name in tqdm(unique_images, desc='scanning'):
            img = np.array(Image.open(
                os.path.join(self.image_dir, f"{name}.tif")
            ))
            image_dims[name] = img.shape[:2]
    
        for patch_id in patch_ids:
            image_name, patch_idx = patch_id.rsplit('_', 1)
            patch_idx = int(patch_idx)
            H, W  = image_dims[image_name]
            cols  = W // self.patch_size
            row   = patch_idx // cols
            col   = patch_idx  % cols
            y, x  = row * self.patch_size, col * self.patch_size
            if y + self.patch_size <= H and x + self.patch_size <= W:
                valid.append(patch_id)
    
        return valid
