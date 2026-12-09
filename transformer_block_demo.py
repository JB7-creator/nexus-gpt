import torch

from src.nexus.model.embeddings import TokenAndPositionEmbedding
from src.nexus.model.transformer_block import TransformerBlock

#Model configuration.
vocab_size=500
embedding_dim=256
context_length=32
num_heads=4

#Create sample token IDs
input_ids=torch.randint(0,vocab_size,(2,context_length))

#Convert token IDs into embeddings
embedding_layer=TokenAndPositionEmbedding(vocab_size=vocab_size,embedding_dim=embedding_dim,max_seq_length=context_length)

embeddings=embedding_layer(input_ids)

#Create one transformer block.
transformer=TransformerBlock(embedding_dim=embedding_dim,num_heads=num_heads,expansion_factor=4,dropout=0.1)

#Process embeddings.
output,attention_weights=transformer(embeddings)

print("Input IDs:",input_ids.shape)
print("Embeddings:",embeddings.shape)
print("Transformer output:",output.shape)
print("Attention weights:",attention_weights.shape)

