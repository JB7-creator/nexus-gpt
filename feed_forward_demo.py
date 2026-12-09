import torch

from src.nexus.model.embeddings import TokenAndPositionEmbedding
from src.nexus.model.multi_head_attention import MultiHeadSelfAttention

from src.nexus.model.feed_forward import FeedForward

#Model configurations
vocab_size=500
embedding_dim=256
context_length=32
num_heads=4

#Create sample token IDs
input_ids=torch.randint(0,vocab_size,(2,context_length))

#Token and positional embeddings
embedding_layer=TokenAndPositionEmbedding(vocab_size=vocab_size,embedding_dim=embedding_dim,max_seq_length=context_length)

embeddings=embedding_layer(input_ids)

#Multi-head attention layer
attention_layer=MultiHeadSelfAttention(embedding_dim=embedding_dim,num_heads=num_heads)

attention_output,attention_weights=attention_layer(embeddings)

#Feed-forward layer
feed_forward=FeedForward(embedding_dim=embedding_dim,hidden_dim=embedding_dim*4)

output=feed_forward(attention_output)

print("Input IDs:",input_ids.shape)
print("Attention output:",attention_output.shape)
print("Feed-forward output:",output.shape)
print("Attention weights:",attention_weights.shape)
