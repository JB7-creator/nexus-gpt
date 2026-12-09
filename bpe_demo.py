from pathlib import Path

from src.nexus.data.text_processor import(
    load_text,
    clean_text,
    split_text
)

from src.nexus.data.tokenizer import CharacterTokenizer
from src.nexus.data.bpe_tokenizer import BPETokenizer

#Load and prepare our text
raw_text=load_text(Path(__file__).resolve().parent / "data" / "raw" / "sample.txt")
cleaned_text=clean_text(raw_text)

train_text,validation_text=split_text(cleaned_text)

#Train character tokenizer
character_tokenizer=CharacterTokenizer()
character_tokenizer.fit(train_text)

#Train BPE tokenizer
bpe_tokenizer=BPETokenizer()
bpe_tokenizer.fit(train_text,num_merges=50)


#Compare tokenisation
sample="Neural networks learn patterns."

character_ids=character_tokenizer.encode(sample)
bpe_ids=bpe_tokenizer.encode(sample)


print("TOKENIZER COMPARISON")
print("--------------------")

print("Original text:",sample)
print("\nCharacter Tokenizer:")
print("Token count:",len(character_ids))
print("Vocabulary size:",character_tokenizer.vocabularly_size())

print("\nBPE tokenizer:")
print("Token count:",len(bpe_ids))
print("Vocabulary",bpe_tokenizer.vocabulary_size())

print("\nDecoded text:")
print(bpe_tokenizer.decode(bpe_ids))

print("\nValidation text:")
validation_ids=bpe_tokenizer.encode(validation_text)
print("Validation token count:",len(validation_ids))