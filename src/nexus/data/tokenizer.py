class CharacterTokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}

    def fit(self, text):
        """Build a vocabulary from training data."""
        characters = sorted(set(text))
        self.vocab = {character: index + 1 for index, character in enumerate(characters)}
        self.vocab["<UNK>"] = 0
        self.inverse_vocab = {index: character for character, index in self.vocab.items()}

    def encode(self, text):
        """Convert characters into numerical IDs."""
        return [self.vocab.get(character, self.vocab["<UNK>"]) for character in text]

    def decode(self, token_ids):
        """Convert numerical IDs back into text."""
        return "".join(self.inverse_vocab.get(token_id, "<UNK>") for token_id in token_ids)

    def vocabularly_size(self):
        return len(self.vocab)