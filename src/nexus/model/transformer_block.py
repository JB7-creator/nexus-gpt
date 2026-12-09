import torch
import torch.nn as nn

from src.nexus.model.multi_head_attention import MultiHeadSelfAttention
from src.nexus.model.feed_forward import  FeedForward 

class TransformedBlock(nn.Module):

    def __init__(self,embedding_dim,num_heads,expansion_factor=4,dropout=0.1):
        super().__init__()

        #Normalization layer
        self.norm1=nn.LayerNorm(embedding_dim)

        #Multi-head self-attention layer
        self.attention=MultiHeadSelfAttention(embedding_dim,num_heads)

        #Normalization layer
        self.norm2=nn.LayerNorm(embedding_dim)
        #Dropout layer
        self.dropout=nn.Dropout(dropout)

        #Feed-forward network
        self.feed_forward=FeedForward(embedding_dim=embedding_dim,expansion_factor=expansion_factor)

        def forward(self,x):
            #Preserve original input through a residual connection.
            attention_output,attention_weights=self.attention(self.norm1(x))
            x=x+self.dropout(attention_output)

            #Apply feed-forward processing
            feed_forward_output=self.feed_forward(self.norm2(x))

            #Self residual connection
            x=x+self.dropout(feed_forward_output)

            return x,attention_weights


