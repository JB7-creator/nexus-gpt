import math

import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

        #Three trainable projections:Query,key and value.
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        #Input shape: (batch_size, sequence_length,embedding_dim)

        batch_size, sequence_length, embedding_dim = x.shape

        #create Query,key and value representations
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        #Caculate how strongly each token relates to every other token
        scores = torch.matmul(Q, K.transpose(-2, -1))

        #Scale the scores to keep their values manageable.
        scores = scores / math.sqrt(embedding_dim)

        #Prevent each token from looking at future tokens.
        future_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=x.device, dtype=torch.bool),
            diagonal=1,
        )

        scores = scores.masked_fill(future_mask, float("-inf"))

        #Convert scores into attention probabilities.
        attention_weights = torch.softmax(scores, dim=-1)

        #Combine value vectors using the attention probabilities.
        output = torch.matmul(attention_weights, V)
        return output, attention_weights

