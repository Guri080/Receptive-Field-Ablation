from dataloader import LandCoverDataset
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from torch.utils.data import DataLoader

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

import albumentations as A
from albumentations.pytorch import ToTensorV2

import json
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from tqdm import tqdm

# ====================== CONFIG ======================
num_images   = 20
target_class = 4
output_folder = "gradcam_results"

BATCH_SIZE    = 32
NUM_WORKERS   = 8

os.makedirs(output_folder, exist_ok=True)
print(f"✅ Saving results to: {output_folder}/")

# ====================== LOAD MODELS ======================
from models import ResNetUnet, BagNetUnet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

myResnet = ResNetUnet().to(device)
mybagnet = BagNetUnet().to(device)

resnet_path = '/scratch/gssodhi/LandCoverDataset/checkpoint/resnet_run1.pth.tar'
bagnet_path = '/scratch/gssodhi/LandCoverDataset/checkpoint/bagnet_run1.pth.tar'

resnet_ckpt = torch.load(resnet_path, map_location=device)
bagnet_ckpt = torch.load(bagnet_path, map_location=device)

myResnet.load_state_dict(resnet_ckpt['model'])
mybagnet.load_state_dict(bagnet_ckpt['model'])

myResnet.eval()
mybagnet.eval()

# ====================== DATASET ======================
DATA_PATH = '/scratch/gssodhi/LandCoverDataset'

val_transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    

val_dataset = LandCoverDataset(
        image_dir=f"{DATA_PATH}/images",
        mask_dir=f"{DATA_PATH}/masks",
        split_file=f"{DATA_PATH}/val.txt",
        patch_size=512,
        transform=val_transform
    )

val_loader = DataLoader(
    val_dataset,  
    batch_size=BATCH_SIZE,
    shuffle=False, 
    num_workers=NUM_WORKERS,
    pin_memory=True)

def grad_cam():
    # ====================== TARGET LAYERS ======================
    # You can change to layer3 if needed
    target_layers_resnet = [myResnet.encoder.layer4[-1]]
    target_layers_bagnet = [mybagnet.encoder.layer4[-1]]

    cam_resnet = GradCAM(model=myResnet, target_layers=target_layers_resnet)
    cam_bagnet = GradCAM(model=mybagnet, target_layers=target_layers_bagnet)

    print(f"✅ Dataset loaded — running {num_images} samples")

    # ====================== MAIN LOOP ======================
    for i in tqdm(range(100, 100 + num_images)):
        img, mask = val_dataset[i]

        img_tensor = img.unsqueeze(0).to(device)
        img_tensor.requires_grad = True   # 🔥 IMPORTANT

        # ====================== FIX MASK ======================
        mask_np = mask.cpu().numpy()

        # Convert one-hot → class map
        if mask_np.ndim == 3:
            mask_np = np.argmax(mask_np, axis=0)

        # Binary mask for target class
        binary_mask = (mask_np == target_class).astype(np.float32)

        targets = [
            SemanticSegmentationTarget(
                category=target_class,
                mask=binary_mask
            )
        ]

        # ====================== GENERATE CAM ======================
        with torch.enable_grad():
            resnet_cam = cam_resnet(
                input_tensor=img_tensor,
                targets=targets
            )[0]

            bagnet_cam = cam_bagnet(
                input_tensor=img_tensor,
                targets=targets
            )[0]

        # ====================== PREP IMAGE ======================
        original_img = img.cpu().permute(1, 2, 0).numpy()

        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])

        original_img = (original_img * std) + mean
        original_img = np.clip(original_img, 0, 1)

        # ====================== VISUALIZATION ======================
        fig = plt.figure(figsize=(20, 5))

        plt.subplot(1, 4, 1)
        plt.imshow(original_img)
        plt.title(f"Image {i:03d}")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.imshow(binary_mask, cmap='gray')
        plt.title(f"Target Mask (Class {target_class})")
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.imshow(original_img)
        plt.imshow(resnet_cam, cmap='jet', alpha=0.6)
        plt.title("ResNet Grad-CAM")
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.imshow(original_img)
        plt.imshow(bagnet_cam, cmap='jet', alpha=0.6)
        plt.title("BagNet Grad-CAM")
        plt.axis("off")

        plt.tight_layout()

        save_path = f"{output_folder}/comparison_{i:03d}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    print(f"\n🎉 Done! Saved {num_images} images to {output_folder}/")


CLASS_NAMES = ['background', 'building', 'woodland', 'water', 'road']

def compute_boundary_interior(model, loader, device, erosion_radius=5):
    # accumulators: per class, interior and boundary
    stats = {c: {'interior_correct': 0, 'interior_total': 0,
                 'boundary_correct': 0, 'boundary_total': 0}
             for c in range(5)}

    model.eval()
    with torch.no_grad():
        for image, mask in tqdm(loader, desc='boundary/interior'):
            image = image.float().to(device)
            pred  = torch.argmax(model(image), dim=1).cpu().numpy()  # [B, H, W]
            mask  = mask.numpy()                                      # [B, H, W]

            for b in range(mask.shape[0]):  # loop over batch
                for c in range(5):
                    target_c = (mask[b] == c)          # binary mask for class c
                    if target_c.sum() == 0:
                        continue

                    interior = binary_erosion(target_c, iterations=erosion_radius)
                    boundary = target_c & ~interior

                    pred_c = (pred[b] == c)

                    if interior.sum() > 0:
                        stats[c]['interior_correct'] += (pred_c & interior).sum()
                        stats[c]['interior_total']   += interior.sum()

                    if boundary.sum() > 0:
                        stats[c]['boundary_correct'] += (pred_c & boundary).sum()
                        stats[c]['boundary_total']   += boundary.sum()

    # compute accuracies
    results = {}
    for c in range(5):
        s = stats[c]
        results[CLASS_NAMES[c]] = {
            'interior_acc': s['interior_correct'] / s['interior_total'] if s['interior_total'] > 0 else None,
            'boundary_acc': s['boundary_correct'] / s['boundary_total'] if s['boundary_total'] > 0 else None,
        }

    return results



## RESNET
# results = compute_boundary_interior(myResnet, val_loader, device)
# save_path = f'/home/gssodhi/comp_vis/ReceptiveFieldAblation/data/resnet_boundary_interior.json'
# with open(save_path, 'w') as f:
#     json.dump(results, f, indent=2)

## BAGNET
save_path = f'/home/gssodhi/comp_vis/ReceptiveFieldAblation/data/bagnet_boundary_interior.json'
results = compute_boundary_interior(mybagnet, val_loader, device)
with open(save_path, 'w') as f:
    json.dump(results, f, indent=2)

print("Saved.")