import torch
import torch_directml

device = torch_directml.device()

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("DirectML available:", torch_directml.is_available())

x = torch.randn(1000, 1000).to(device)
y = torch.randn(1000, 1000).to(device)

z = torch.matmul(x, y)

print("GPU computation successful!")