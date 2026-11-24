import torch
import torch_directml
from torchvision import models

device = torch_directml.device()

print("Device:", device)

model = models.resnet18(weights=None)
model = model.to(device)

x = torch.randn(2, 3, 224, 224).to(device)

with torch.no_grad():
    output = model(x)

print("Output shape:", output.shape)
print("ResNet18 GPU test successful!")