import torch
from torch.utils.data import Dataset,DataLoader

class LanguageModelDataset(Dataset):
    def __init__(self,token_ids,sequence_length):
        self.tokens=torch.tensor(token_ids,dtype=torch.long)
        self.sequence_length=sequence_length
    
    def __len__(self):
        return max(0, self.tokens.size(0) - self.sequence_length)

    def __getitem__(self, index):
        """Return an input sequence and its next-token targets."""
        start = index
        end = start + self.sequence_length
        return self.tokens[start:end], self.tokens[start + 1:end + 1]


def create_dataloader(dataset, batch_size=4, shuffle=True):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )