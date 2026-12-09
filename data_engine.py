from pathlib import Path

from src.nexus.data.text_processor import(
    load_text,
    clean_text,
    split_text
)

from src.nexus.data.tokenizer import CharacterTokenizer

from src.nexus.data.dataset import(
    LanguageModelDataset,
    create_dataloader
)

def run_data_engine():
    #1. Load and clean the text data
    raw_text=load_text(Path(__file__).resolve().parent / "data" / "raw" / "sample.txt")
    cleaned_text=clean_text(raw_text)

    #2. Split training and validation data
    train_text,validation_text=split_text(cleaned_text)

    #3. Build tokenizer using training data only
    tokenizer=CharacterTokenizer()
    tokenizer.fit(train_text)

    #4. Convert text into token IDs
    train_tokens=tokenizer.encode(train_text)
    validation_tokens=tokenizer.encode(validation_text)

    #5.Create datasets
    train_dataset=LanguageModelDataset(train_tokens,sequence_length=20)

    validation_dataset=LanguageModelDataset(validation_tokens,sequence_length=20)

    #6. Create dataloaders
    train_loader=create_dataloader(train_dataset,batch_size=4,shuffle=False)
    validation_loader=create_dataloader(validation_dataset,batch_size=4,shuffle=False)

    #7.Display pipeline information
    print("NEXUS DATA ENGINE PIPELINE")
    print("-------------------------")

    print("vocabularly size:", tokenizer.vocabularly_size())
    print("Training tokens:", len(train_tokens))
    print("Validation tokens:", len(validation_tokens))

    print("Training sequences",len(train_dataset))
    print("Validation sequences",len(validation_dataset))


    #8. Inspect one training batch
    for x,y in train_loader:
        print("\nTraining batch:")
        print("Input shape:",x.shape)
        print("Target shape:",y.shape)

        print("\nFirst input:")
        print(tokenizer.decode(y[0].tolist()))
        break

    return tokenizer,train_loader,validation_loader


if __name__=="__main__":
    run_data_engine()

    
