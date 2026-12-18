# Dropout is typically used after fully connected layers in neural nets

import torch
import torch.nn as nn

drop = nn.Dropout(p=0.5) # common dropout rates: p = 0.2 to 0.5
x = torch.ones(10)
drop.train() # Enable dropout
print(drop(x)) # Some elements will be zeroes


# output
# tensor([2., 2., 0., 0., 2., ...])
# we have two's instead of ones because the outputs are scaled by a factor of 1/(1-p) 