import torch
import torch_directml

device = torch_directml.device()

print(device)

torch.randn(1000, 1000).to(device)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("directml available:", torch_directml.is_available())
