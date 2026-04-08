import torch
import torch.nn as nn
import torchvision.models as models


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )


class _ResNetEncoder(nn.Module):
    def __init__(self, resnet):
        super().__init__()
        self.conv1   = resnet.conv1
        self.bn1     = resnet.bn1
        self.relu    = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1  = resnet.layer1
        self.layer2  = resnet.layer2
        self.layer3  = resnet.layer3
        self.layer4  = resnet.layer4

    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x0, x1, x2, x3, x4


class _ResNetDecoder(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        self.up4   = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.conv4 = conv_block(1024 + 1024, 1024)

        self.up3   = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv3 = conv_block(512 + 512, 512)

        self.up2   = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = conv_block(256 + 256, 256)

        self.up1   = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.conv1 = conv_block(64 + 64, 64)

        self.final = nn.Sequential(
            nn.Conv2d(64, num_classes, kernel_size=1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        )

    def forward(self, x0, x1, x2, x3, x4):
        d4 = self.conv4(torch.cat([self.up4(x4), x3], dim=1))
        d3 = self.conv3(torch.cat([self.up3(d4), x2], dim=1))
        d2 = self.conv2(torch.cat([self.up2(d3), x1], dim=1))
        d1 = self.conv1(torch.cat([self.up1(d2), x0], dim=1))
        return self.final(d1)

class ResNetUnet(nn.Module):
    def __init__(self, num_classes=5, freeze_encoder=True):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.encoder = _ResNetEncoder(resnet)
        self.decoder = _ResNetDecoder(num_classes=num_classes)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, x):
        x0, x1, x2, x3, x4 = self.encoder(x)
        return self.decoder(x0, x1, x2, x3, x4)


#-----------------------BAGNET-------------------------------------------------------
#-------(https://github.com/berenslab/bagnetsv2/blob/master/bagnetsv2.py)------------

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, kernel_size=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=kernel_size, stride=stride, padding=(kernel_size - 1) // 2, bias=False) 
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = self.relu(out)

        return out


class BagNet(nn.Module):

    def __init__(self, block, layers, strides=[1, 2, 2, 2], kernel3=[0, 0, 0, 0], num_classes=1000, avg_pool=True):
        self.inplanes = 64
        super(BagNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=strides[0], kernel3=kernel3[0], prefix='layer1')
        self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], kernel3=kernel3[1], prefix='layer2')
        self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], kernel3=kernel3[2], prefix='layer3')
        self.layer4 = self._make_layer(block, 512, layers[3], stride=strides[3], kernel3=kernel3[3], prefix='layer4')
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.avg_pool = avg_pool
        self.block = block

        # Kaiming initialization from resnet
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1, kernel3=0, prefix=''):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        kernel = 1 if kernel3 == 0 else 3
        layers.append(block(self.inplanes, planes, stride, downsample, kernel_size=kernel))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            kernel = 1 if kernel3 <= i else 3
            layers.append(block(self.inplanes, planes, kernel_size=kernel))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.avg_pool:
            x = self.avgpool(x).flatten(start_dim=1)
            x = self.fc(x)
        else:
            x = x.permute(0,2,3,1).contiguous()
            x = self.fc(x)

        return x
    

def get_bagnet(name, weights, strides=[2, 2, 2, 1], **kwargs):
    """
    Get bagnet33, bagnet17 or bagnet9.
    
    Parameters
    ----------
    name : string
        This should be one of the BagNets.
    weights : string
        Can be DEFAULT or None, DEFAULT will load the weights pretrained 
        on imagenet, anything else will return a model with randomly 
        initialized weights.
    """ 
    if name == 'bagnet33':
        model = BagNet(Bottleneck, [3, 4, 6, 3], strides=strides, kernel3=[1,1,1,1], **kwargs)
    elif name == 'bagnet17':
        model = BagNet(Bottleneck, [3, 4, 6, 3], strides=strides, kernel3=[1,1,1,0], **kwargs)
    elif name == 'bagnet9':
        model = BagNet(Bottleneck, [3, 4, 6, 3], strides=strides, kernel3=[1,1,0,0], **kwargs)
    else:
        raise Exception('Bagnet not supported, try bagnet9, bagnet17 or bagnet33')
    
    # To mimic tochvision get_model

    model_files = {'bagnet33' : '/scratch/gssodhi/LandCoverDataset/bagnet_weights/bagnet33_imagenet_pretrained.pt',
                  'bagnet17' : '/scratch/gssodhi/LandCoverDataset/bagnet_weights/bagnet17_imagenet_pretrained.pt'}
    
    if weights == 'DEFAULT':
        model.load_state_dict(torch.load(model_files[name], map_location=torch.device('cpu'), weights_only=True))

    return model


class _BagNetEncoder(nn.Module):
    def __init__(self, bagnet):
        super().__init__()
        self.conv1 = bagnet.conv1
        self.bn1 = bagnet.bn1
        self.relu = bagnet.relu
        self.layer1 = bagnet.layer1
        self.layer2 = bagnet.layer2
        self.layer3 = bagnet.layer3
        self.layer4 = bagnet.layer4
    
    
    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(x0)  # no maxpool!
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x0, x1, x2, x3, x4


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )


class _BagNetDecoder(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        # merge x3 and x4 (both 64×64) before upsampling
        self.merge = conv_block(2048 + 1024, 2048)

        # then decode normally
        self.up3   = nn.ConvTranspose2d(2048, 512, kernel_size=2, stride=2)
        self.conv3 = conv_block(512 + 512, 512)

        self.up2   = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv2 = conv_block(256 + 256, 256)

        self.up1   = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        self.conv1 = conv_block(64 + 64, 64)

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x0, x1, x2, x3, x4):
        # merge x3 and x4 since they're the same spatial size
        x = self.merge(torch.cat([x4, x3], dim=1))  # 64×64×2048

        d3 = self.conv3(torch.cat([self.up3(x),  x2], dim=1))  # 128×128
        d2 = self.conv2(torch.cat([self.up2(d3), x1], dim=1))  # 256×256
        d1 = self.conv1(torch.cat([self.up1(d2), x0], dim=1))  # 512×512
        return self.final(d1)                                  # 512×512×num_classes

class BagNetUnet(nn.Module):
    def __init__(self):
        super().__init__()
        bagnet = get_bagnet(
            name='bagnet33',
            weights='DEFAULT'
        )

        self.encoder = _BagNetEncoder(bagnet)
        self.decoder = _BagNetDecoder()

    def forward(self, x):
        x0, x1, x2, x3, x4 = self.encoder(x)

        unetOut = self.decoder(x0, x1, x2, x3, x4)

        return unetOut