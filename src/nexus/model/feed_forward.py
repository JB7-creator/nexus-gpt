import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=None, expansion_factor=4):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embedding_dim * expansion_factor

        #Expand the representation
        self.expand = nn.Linear(embedding_dim, hidden_dim)
        #Apply non-linear activities
        self.activation = nn.GELU()

        #Project back to the original dimension
        self.project = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x):
        #First transformation
        x = self.expand(x)

        #Introduce non-linearity
        x = self.activation(x)

        #Return to the original dimension
        x = self.project(x)
        return x
