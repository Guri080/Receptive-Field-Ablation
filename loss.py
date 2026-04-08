import torch
import torch.nn as nn

class CE_Dice_Loss(nn.Module):
    def __init__(self, num_classes=5, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth      = smooth
        self.ce          = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)

        pred   = torch.softmax(pred, dim=1)
        target = torch.stack(
            [target == c for c in range(self.num_classes)], dim=1
        ).float()

        intersection = (pred * target).sum(dim=(2, 3))
        union        = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice_loss    = 1 - ((2 * intersection + self.smooth) / (union + self.smooth)).mean()

        return ce_loss + dice_loss