import torch.nn as nn
from src.nexus.model.embeddings import TokenAndPositionEmbedding
from src.nexus.model.transformer_block import TransformerBlock

class NexusGpt(nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_seq_length, num_heads, num_layers, dropout=0.1):
        super().__init__()

        # Convert token IDs into embeddings
        self.embedding = TokenAndPositionEmbedding(vocab_size, embedding_dim, max_seq_length)
        self.dropout = nn.Dropout(dropout)

        # Stack multiple transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, dropout=dropout) for _ in range(num_layers)
        ])

        # Normalize the final representations
        self.final_norm = nn.LayerNorm(embedding_dim)

        # Convert vectors into vocabulary scores
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, input_ids, return_attentions=False):
        # Convert token IDs into embeddings
        x = self.embedding(input_ids)
        x = self.dropout(x)

        # Pass through every transformer block
        all_attentions = []

        for block in self.transformer_blocks:
            x, attention_weights = block(x)
            if return_attentions:
                all_attentions.append(attention_weights)

        # Final normalization
        x = self.final_norm(x)

        # Produce next-token scores
        logits = self.lm_head(x)
        if return_attentions:
            return logits, all_attentions
        return logits
