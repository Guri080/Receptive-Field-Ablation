import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
import argparse
import csv
import numpy as np

import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import binary_dilation

from dataloader import LandCoverDataset
from loss import CE_Dice_Loss
from models import BagNetUnet, ResNetUnet
import train_config as config

from torch.cuda.amp import GradScaler, autocast


def boundary_f1(pred_mask, target_mask, threshold=2):
    scores = []
    for i in range(pred_mask.shape[0]):
        pred   = pred_mask[i]
        target = target_mask[i]

        pred_boundary   = pred   ^ binary_dilation(pred)
        target_boundary = target ^ binary_dilation(target)
        target_dilated  = binary_dilation(target_boundary, iterations=threshold)

        tp = (pred_boundary & target_dilated).sum()
        fp = (pred_boundary & ~target_dilated).sum()
        fn = (target_boundary & ~binary_dilation(pred_boundary,
                                                  iterations=threshold)).sum()

        precision = tp / (tp + fp + 1e-6)
        recall    = tp / (tp + fn + 1e-6)
        scores.append(2 * precision * recall / (precision + recall + 1e-6))

    return np.mean(scores)


def per_class_iou(pred, target, num_classes=5):
    ious = []
    for c in range(num_classes):
        pred_c        = (pred == c)
        target_c      = (target == c)
        intersection  = (pred_c & target_c).sum().item()
        union         = (pred_c | target_c).sum().item()
        ious.append(float('nan') if union == 0 else intersection / union)
    return ious

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    running_loss = 0.0

    for image, mask in tqdm(loader, desc='train'):
        image = image.float().to(device)
        mask  = mask.long().to(device)

        optimizer.zero_grad()

        with autocast():                    # runs in fp16
            out  = model(image)
            loss = criterion(out, mask)

        scaler.scale(loss).backward()       # scales loss to avoid fp16 underflow
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    return running_loss / len(loader)

def evaluate(model, loader, criterion, device, calc_bf1):
    model.eval()
    running_loss = 0.0
    all_preds    = []
    all_targets  = []

    with torch.no_grad():
        for image, mask in tqdm(loader, desc='eval'):
            image = image.float().to(device)
            mask  = mask.long().to(device)

            out  = model(image)
            loss = criterion(out, mask)
            running_loss += loss.item()

            all_preds.append(torch.argmax(out, dim=1).cpu())
            all_targets.append(mask.cpu())

    all_preds   = torch.cat(all_preds,   dim=0)  # [N, H, W]
    all_targets = torch.cat(all_targets, dim=0)  # [N, H, W]

    ious     = per_class_iou(all_preds, all_targets)
    mean_iou = np.nanmean(ious)
    bf1      = boundary_f1(all_preds.numpy(),
                           all_targets.numpy()) if calc_bf1 else float('nan')

    return running_loss / len(loader), ious, mean_iou, bf1


parser = argparse.ArgumentParser(description='Run data approximation model')
parser.add_argument('--run',     type=str)
parser.add_argument('--encoder', type=str, help='choose: bagnet | resnet')
parser.add_argument('--freeze',  action='store_true')
cli_args = parser.parse_args()

DATA_PATH       = '/scratch/gssodhi/LandCoverDataset'
MODEL_SAVE_PATH = f"/scratch/gssodhi/LandCoverDataset/checkpoint/{cli_args.run}.pth.tar"
LOG_PATH        = f"/home/gssodhi/comp_vis/ReceptiveFieldAblation/data/{cli_args.run}.csv"
image_dir       = f"{DATA_PATH}/images"
mask_dir        = f"{DATA_PATH}/masks"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"=> Using device: {device}")

train_transform = A.Compose([
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
    ToTensorV2()
])

train_dataset = LandCoverDataset(
    image_dir  = image_dir,  mask_dir  = mask_dir,
    split_file = f"{DATA_PATH}/train.txt",
    patch_size = 512,        transform = train_transform
)
val_dataset = LandCoverDataset(
    image_dir  = image_dir,  mask_dir  = mask_dir,
    split_file = f"{DATA_PATH}/val.txt",
    patch_size = 512,        transform = val_transform
)

train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                          shuffle=True,  num_workers=config.NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=config.BATCH_SIZE,
                          shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True)
print("=> Loaders loaded...")

MODEL_FACTORY = {'bagnet': BagNetUnet, 'resnet': ResNetUnet}
myModel   = MODEL_FACTORY[cli_args.encoder]().to(device)
criterion = CE_Dice_Loss(num_classes=5)
optimizer = Adam(myModel.parameters(), lr=config.LEARNING_RATE)

with open(LOG_PATH, 'w', newline='') as f:
    csv.writer(f).writerow([
        'epoch', 'train_loss', 'val_loss', 'mIoU', 'boundary_f1',
        'iou_background', 'iou_building', 'iou_woodland', 'iou_water', 'iou_road'
    ])

class_names = ['background', 'building', 'woodland', 'water', 'road']

scaler = GradScaler()

for epoch in range(config.EPOCHS):

    if cli_args.freeze and epoch == 0:
        print("=> Freezing encoder...")
        for param in myModel.encoder.parameters():
            param.requires_grad = False

    if cli_args.freeze and epoch == config.UNFREEZE_EPOCH:
        print("=> Unfreezing encoder...")
        for param in myModel.encoder.parameters():
            param.requires_grad = True
        for g in optimizer.param_groups:
            g['lr'] *= 0.1
    
    train_loss = train_one_epoch(myModel, train_loader, optimizer, criterion, device, scaler)
    val_loss, ious, mean_iou, bf1 = evaluate(
        myModel, val_loader, criterion, device,
        calc_bf1 = epoch % 5 == 0
    )

    torch.save({
        'epoch':     epoch,
        'model':     myModel.state_dict(),
        'optimizer': optimizer.state_dict()
    }, MODEL_SAVE_PATH)

    print(f"epoch: {epoch+1}/{config.EPOCHS} | train: {train_loss:.4f} | val: {val_loss:.4f} | mIoU: {mean_iou:.4f} | bF1: {bf1:.4f}")
    for name, iou in zip(class_names, ious):
        print(f"  {name}: {iou:.4f}")

    with open(LOG_PATH, 'a', newline='') as f:
        csv.writer(f).writerow([epoch+1, train_loss, val_loss, mean_iou, bf1, *ious])