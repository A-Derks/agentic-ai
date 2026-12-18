import torch
import torch.nn.functional as F
from word_embedding import word_embedding_2d

def single_head_self_attention_torch(words: torch.Tensor, d_head: int, seed: int = None) -> torch.Tensor:
    """
    Computes single head self-attention over a sequence of words using PyTorch.
    :param words: torch.Tensor of shape (n_words, d_model), input word vectors.
    :param d_head: dimensionality of the attention heads.
    :param seed: Optional [int], for reproducibility of random weight matrices.
    :return: attention: torch.Tensor of shape (n_words, d_model), the attended representations.
    """
    torch.manual_seed(seed)

    n_words, d_model = words.shape
    # init weight matrices for Q,K,V
    # These will each be updated in the backprop
    W_Q = torch.randint(0,3, (d_model, d_head), dtype = torch.float32)
    W_K = torch.randint(0,3, (d_model, d_head), dtype = torch.float32)
    W_V = torch.randint(0,3, (d_model, d_head), dtype = torch.float32)
    # Compute Q, K, V
    Q, K, V = words @ W_Q, words @ W_K, words @ W_V

    # compute scaled dot-product attention scores
    scores = Q @ K.transpose(0, 1)
    scores_scaled = scores / (d_head ** 0.5)

    #Apply softmax along the key dim
    weights = F.softmax(scores_scaled, dim = 1)

    # Compute weighted sum of values
    attention = weights @ V

    return attention

if __name__ == "__main__":
    sentence = "The cat is black"
    word_embedding = word_embedding_2d(sentence)
    words = torch.tensor(word_embedding)
    attention_output = single_head_self_attention_torch(words, d_head=1, seed = 42)
    print(attention_output)