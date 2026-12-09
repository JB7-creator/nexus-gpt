from pathlib import Path

import torch

from src.nexus.data.text_processor import load_text,clean_text,split_text
from src.nexus.data.bpe_tokenizer import BPETokenizer
from src.nexus.model.embeddings import TokenAndPositionEmbedding

#Load and prepare our text.
raw_text=load_text(Path(__file__).resolve().parent / "data" / "raw" / "sample.txt")
cleaned_text=clean_text(raw_text)
train_text,validation_text=split_text(cleaned_text)

#Train the tokenizer using training text only
tokenizer=BPETokenizer()
tokenizer.fit(train_text,num_merges=100)

#Covert test into tokens
token_ids=tokenizer.encode(train_text)

#Define our model dimensions
context_length=32
embedding_dimensions=64
vocabulary_size=tokenizer.vocabulary_size()


#Prepare two sequences as one batch
input_ids=torch.tensor(
    [token_ids[:context_length], token_ids[context_length:2*context_length]],
    dtype=torch.long,
)


#Create embedding layer.
embedding_layer=TokenAndPositionEmbedding(
    vocab_size=vocabulary_size,
    embedding_dim=embedding_dimensions,
    max_seq_length=context_length,
)

#Convert token IDs into embedding vectors.
embeddings=embedding_layer(input_ids)

#Display results
print("Vocabulary size:",vocabulary_size)
print("Input shape:",input_ids.shape)
print("Embeddings shape:",embeddings.shape)
print("First token ID:",input_ids[0,0].item())
print("First token vector:",embeddings[0,0])