import torch
from single_head_attention import single_head_self_attention_torch

def multi_head_attention(words: torch.Tensor, num_heads: int = 2, seed: int = 42) -> torch.Tensor:
    n_words, d_model = words.shape
    assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

    d_head = d_model // num_heads
    all_heads = []

    for kk in range(num_heads):
        # backprop emulation with different seeds for each head
        head_output = single_head_self_attention_torch(words, d_head, seed =seed + kk)
        all_heads.append(head_output)

    multi_head_output = torch.cat(all_heads, dim = -1)

    # Final projection: W_O of shape (d_model, d_model)
    torch.manual_seed(seed)
    W_O = torch.randn(d_model, d_model)
    final_output = multi_head_output @ W_O

    return final_output