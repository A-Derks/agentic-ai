import torch
import torch.nn as nn
import math
from sklearn.decomposition import PCA

def word_embedding_2d(sentence: str):
    # Define words and word2id
    words = sentence.split()
    word2id = {word: i for i, word in enumerate(set(sentence.split()))}

    # Create input tensor
    input_ids = torch.tensor([word2id[word] for word in words])

    # Define and apply embedding layer
    alpha = 4
    embedding_size = math.ceil(alpha * math.log(len(word2id)))
    embedding_layer = nn.Embedding(len(words), embedding_size)
    embeddings = embedding_layer(input_ids).detach().numpy()

    # Reduce to 2d with PCA
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    return embeddings_2d

if __name__ == "__main__":
    sentence = "I am taking the LLM class in the summer"
    embeddings = word_embedding_2d(sentence)
    print(embeddings)
