import torch
import torch.nn as nn
from torchvision.models import densenet121

class DenseNetXRayClassifier(nn.Module):
    def __init__(self, num_classes=14):
        super(DenseNetXRayClassifier, self).__init__()
        # Pretrained DenseNet-121 classifier (standard for CheXpert/ChestXray14)
        self.model = densenet121(pretrained=True)
        # Adapt input conv layer for single channel grayscale X-Rays
        self.model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Replace classifier
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(
            nn.Linear(in_features, num_classes),
            nn.Sigmoid() # Multi-label probability
        )

    def forward(self, x):
        return self.model(x)