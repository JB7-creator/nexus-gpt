import math
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self,embedding_dim,num_heads):
        super() .__init__()

        if embedding_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by the number of heads")

        self.embedding_dim=embedding_dim
        self.num_heads=num_heads
        self.head_dim=embedding_dim // num_heads

        #Project input Query,key and value
        self.query=nn.Linear(embedding_dim,embedding_dim)
        self.key=nn.Linear(embedding_dim,embedding_dim)
        self.value=nn.Linear(embedding_dim,embedding_dim)

        #Combine information from all attention heads
        self.output_projection=nn.Linear(embedding_dim,embedding_dim)

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape

        #Generate Query,key and value matrices
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        #Split each representation into multiple heads
        Q = Q.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, sequence_length, self.num_heads, self.head_dim).transpose(1, 2)

        #Calculate attention scores for every head
        scores = torch.matmul(Q, K.transpose(-2, -1))

        #Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        #Create causal mask to block future tokens.
        future_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))

        #Convert scores into attention probabilities
        attention_weights = torch.softmax(scores, dim=-1)

        #Combine value vectors
        output = torch.matmul(attention_weights, V)

        #Join all attention heads together.
        output = output.transpose(1, 2).contiguous()

        output = output.view(batch_size, sequence_length, self.embedding_dim)

        #Final learned projection.
        output = self.output_projection(output)
        return output, attention_weights


MultiHeadSelfAttention = MultiHeadAttention
                                   

