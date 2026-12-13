import json
from pathlib import Path, path
import re
from collections import Counter


class BPETokenizer:
    def __init__(self):
        self.vocab = {}
        self.inverse_vocab = {}
        self.merges = []
        self.unknown_token = "<UNK>"

    def split_text(self, text):
        return re.findall(r"\s+|[^\w\s]|\w+", text, flags=re.UNICODE)

    def get_pair_counts(self, word_counts):
        """Count adjacent symbol pairs, weighted by word frequency."""
        pair_counts = Counter()
        for symbols, frequency in word_counts.items():
            for index in range(len(symbols) - 1):
                pair_counts[(symbols[index], symbols[index + 1])] += frequency
        return pair_counts

    def merge_pair(self, word_counts, pair):
        """Merge every occurrence of an adjacent pair."""
        updated_counts = Counter()
        first, second = pair

        for symbols, frequency in word_counts.items():
            merged_symbols = []
            index = 0
            while index < len(symbols):
                if (
                    index < len(symbols) - 1
                    and symbols[index] == first
                    and symbols[index + 1] == second
                ):
                    merged_symbols.append(first + second)
                    index += 2
                else:
                    merged_symbols.append(symbols[index])
                    index += 1
            updated_counts[tuple(merged_symbols)] += frequency

        return updated_counts

    def fit(self, text, num_merges=1000):
        """Learn frequent subword combinations from training text."""
        pieces = self.split_text(text)
        word_counts = Counter(
            tuple(list(piece) + ["</w>"])
            for piece in pieces
            if not piece.isspace()
        )

        initial_tokens = {self.unknown_token, "</w>"}
        for piece in pieces:
            if piece.isspace():
                initial_tokens.add(piece)
        for symbols in word_counts:
            initial_tokens.update(symbols)

        self.vocab = {self.unknown_token: 0}
        for token in sorted(initial_tokens - {self.unknown_token}):
            self.vocab[token] = len(self.vocab)

        self.merges = []
        for _ in range(num_merges):
            pair_counts = self.get_pair_counts(word_counts)
            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            word_counts = self.merge_pair(word_counts, best_pair)
            merged_token = best_pair[0] + best_pair[1]
            if merged_token not in self.vocab:
                self.vocab[merged_token] = len(self.vocab)
                self.merges.append(best_pair)

        self.inverse_vocab = {
            token_id: token for token, token_id in self.vocab.items()
        }

    def apply_merges(self, symbols):
        """Apply learned merges in the order they were learned."""
        symbols = list(symbols)
        for first, second in self.merges:
            merged_symbols = []
            index = 0
            while index < len(symbols):
                if (
                    index < len(symbols) - 1
                    and symbols[index] == first
                    and symbols[index + 1] == second
                ):
                    merged_symbols.append(first + second)
                    index += 2
                else:
                    merged_symbols.append(symbols[index])
                    index += 1
            symbols = merged_symbols
        return symbols

    def encode(self, text):
        """Convert text into BPE token IDs."""
        token_ids = []
        for piece in self.split_text(text):
            if piece.isspace():
                symbols = [piece]
            else:
                symbols = self.apply_merges(list(piece) + ["</w>"])
            token_ids.extend(
                self.vocab.get(symbol, self.vocab[self.unknown_token])
                for symbol in symbols
            )
        return token_ids

    def decode(self, token_ids):
        """Convert token IDs back into readable text."""
        pieces = []
        for token_id in token_ids:
            token = self.inverse_vocab.get(token_id, self.unknown_token)
            pieces.append(token.replace("</w>", ""))
        return "".join(pieces)

    def vocabulary_size(self):
        return len(self.vocab)

    def save(self,file_path):
        """Save tokenizer vocabulary and merge rules."""

        path= Path(file_path)
        path.parent.mkdir(parents=True,exist_ok=True)

        tokenizer_data={
            "vocab":self.vocab,
            "merges":self.merges,
            "unknown_token":self.unknown_token
        }    
        with open(path, "w", encoding="utf-8") as file:
            json.dump(tokenizer_data, file, indent=4)

            print(f"Tokenizer saved to {file_path}")

        @classmethod
        def load(cls,file_path):
            """Restore a  previously saved tokenizer."""

            path=path(file_path)

            if not path.exists():
                raise FileNotFoundError(f"Tokenizer file not found: {file_path}")
            with open(path, "r", encoding="utf-8") as file:
                tokenizer_data=json.load(file)

                tokenizer=cls()
                tokenizer.vocab=tokenizer_data["vocab"]
                tokenizer.merges=[tuple(merge) for merge in tokenizer_data["merges"]]

                tokenizer.unknown_token=tokenizer_data["unknown_token"]

                tokenizer.inverse_vocab={int(index):token for token, index in tokenizer.vocab.items()}

                return tokenizer




