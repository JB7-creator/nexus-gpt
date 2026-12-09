from pathlib import Path
import torch

from src.nexus.data.text_processor import(
    load_text,
    clean_text,
    split_text
)

from src.nexus.data.bpe_tokenizer import BPETokenizer
from src.nexus.model.gpt import NexusGpt

#1. Load and prepare the training text
raw_text=load_text(Path(__file__).resolve().parent / "data" / "raw" / "sample.txt")
cleaned_text=clean_text(raw_text)

train_text,validation_text=split_text(cleaned_text)

#2.Train the tokenizer on training text.
tokenizer=BPETokenizer()
tokenizer.fit(train_text,num_merges=100)

vocab_size=tokenizer.vocabulary_size()

#Convert text into token IDs

token_ids=tokenizer.encode(train_text)

context_length=32

input_ids=torch.tensor([token_ids[:context_length]],dtype=torch.long)

#4.Build NEXUSGPT
model=NexusGpt(
    vocab_size=vocab_size,
    max_seq_length=context_length,
    embedding_dim=64,
    num_heads=4,
    num_layers=2,
    dropout=0.1
)


#5. Send tokens through the model
logits,attention=model(input_ids,return_attentions=True)


#6.Display model information

total_parameters =sum(parameter.numel() for parameter in model.parameters())


print("NEXUS-GPT MODEL")
print("----------------")
print("Total parameters:",total_parameters)
print("Context length:",context_length)
print("Vocabularly size:",vocab_size)
print("Input shape:",input_ids.shape)
print("Logits shape:",logits.shape)
print("Number of Transformer blocks:",len(model.transformer_blocks))
print("Attention shape:",attention[0].shape)
print("Total parameters:",total_parameters)