import torch
import torch.nn as nn
import torchvision.models as models


def dual_pool_vector(feat: torch.Tensor) -> torch.Tensor:
    """Concatenate global average and max spatial pooling into one defect-sensitive vector."""
    avg_p = torch.mean(feat, dim=(2, 3))
    max_p = torch.amax(feat, dim=(2, 3))
    return torch.cat([avg_p, max_p], dim=1)


class ScratchDefectCNN(nn.Module):
    """Simple 4-block CNN baseline trained from scratch with Dual Avg+Max pooling."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 192, 3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(192 * 2, 1))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-2]

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        v = dual_pool_vector(self.features(x))
        return v / (v.norm(dim=1, keepdim=True) + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(dual_pool_vector(self.features(x))).squeeze(1)


class DualPoolingTransferCNN(nn.Module):
    """Transfer-learning defect detector combining Global Avg + Max spatial pooling for micro-cracks."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet18(weights=weights)
            self.features = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
            channels = 512
        elif backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            self.features = base.features
            channels = 576
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(channels * 2, 1))

    @property
    def gradcam_layer(self) -> nn.Module:
        if self.backbone_name == "resnet18":
            return self.features[-1][-1]
        return self.features[-1]

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        v = dual_pool_vector(self.features(x))
        return v / (v.norm(dim=1, keepdim=True) + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(dual_pool_vector(self.features(x))).squeeze(1)


def build_model(arch_name: str, pretrained: bool = True) -> nn.Module:
    if arch_name == "ScratchCNN":
        return ScratchDefectCNN()
    if arch_name == "MobileNetV3-Small":
        return DualPoolingTransferCNN("mobilenet_v3_small", pretrained=pretrained)
    if arch_name == "ResNet18":
        return DualPoolingTransferCNN("resnet18", pretrained=pretrained)
    raise ValueError(f"Unknown architecture: {arch_name}")
