import torch
import torch.nn as nn

class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_length):
        super().__init__()
        self.max_seq_length=max_seq_length

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_length,
            embedding_dim=embedding_dim,
        )

    def forward(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError("Input must have shape (batch_size, sequence_length)")

        sequence_length = input_ids.shape[1]
        if sequence_length > self.max_seq_length:
            raise ValueError("Sequence length exceeds the model's maximum context length")

        token_vectors = self.token_embedding(input_ids)
        positions = torch.arange(sequence_length, device=input_ids.device)
        position_vectors = self.position_embedding(positions)
        return token_vectors + position_vectors