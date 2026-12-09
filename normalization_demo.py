import torch
from src.nexus.model.normalization import(ResidualAdd,LayerNormalization)

#Example input:batch,sequence_length,embedding_dim
x=torch.randn(2,32,256)

#Simulate a transformation from another neural network layer.
transformed=torch.randn(2,32,256)

#Apply layer normalization
normalization=LayerNormalization(embedding_dim=256)
output=normalization(transformed)

print("Original input:",x.shape)
print("Transformed input:",transformed.shape)
print("After residual addition:",(x+transformed).shape)
print("After layer normalization:",output.shape)



