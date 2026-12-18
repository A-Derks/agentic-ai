import numpy as np

# oneliner - you WILL have issues with this
def softmax(x):
    return np.exp(x)/np.sum(np.exp(x))

def softmax2(x):
    x_shifted = x - np.max(x)
    exps = np.exp(x_shifted)
    return exps / np.sum(exps)

