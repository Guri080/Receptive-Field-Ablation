from PIL import Image
import numpy as np
import os

def is_informative(mask_patch, min_foreground=0.05):
    foreground_ratio = (mask_patch > 0).mean()
    return foreground_ratio >= min_foreground


def get_patch(image_path, mask_path, patch_size=224, overlap=0.5):
    image = np.array(Image.open(image_path))
    mask  = np.array(Image.open(mask_path))

    H, W  = image.shape[:2]
    step  = int(patch_size * (1 - overlap))

    patches = []
    for y in range(0, H - patch_size + 1, step):
        for x in range(0, W - patch_size + 1, step):
            img_patch  = image[y:y+patch_size, x:x+patch_size]
            mask_patch = mask [y:y+patch_size, x:x+patch_size]
            
            # Skip is image is uninformative (1 class or less)
            if is_informative(mask_patch):
                continue

            patches.append((img_patch, mask_patch))

    return patches

if __name__ == '__main__':
    data_path = '/scratch/gssodhi/LandCoverDataset/images'
    mask_path = '/scratch/gssodhi/LandCoverDataset/masks'

    all_images = os.listdir(data_path)

    for img_name in all_images:
        img_path = os.path.join(data_path, img_name)
        msk_path =  os.path.join(mask_path, img_name)

        patches = 

