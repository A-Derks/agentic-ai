import torch
import torch.nn as nn

x = torch.randn(3,5) # 3 samples, 5 features
layer_norm = nn.LayerNorm(5)
output = layer_norm(x)