import torch
import torch.nn as nn

x = torch.randn(100,100)
layer = nn.Linear(in_features=100, out_features=10)
output = layer(x)

print(output)