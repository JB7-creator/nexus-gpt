from pathlib import Path

def load_text(file_path):
    """Read a text file and return its content"""

    path=Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return path.read_text(encoding="utf-8")

def clean_text(text):
    """Clean unnecessary whitespace."""
    lines=[line.strip() for line in text.splitlines()]
    cleaned_lines=[line for line in lines if line]

    return "\n".join(cleaned_lines)


def split_text(text,validation_ratio=0.2):
    """Split test into training and validation documents."""
    documents=[
        document.strip()
        for document in text.split("\n")
        if document.strip()
    ]

    if len(documents)<2:
        raise ValueError("At least two documennts are required to split into training and valiation")
    split_index=int(len(documents)*(1-validation_ratio))
    split_index=max(1,min(split_index,len(documents)-1))
    train_text="\n".join(documents[:split_index])
    validation_text="\n".join(documents[split_index:])
    return train_text,validation_text