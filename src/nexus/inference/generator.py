import torch

from src.nexus.inference.sampling import (
    greedy_sampling,
    temperature_sampling,
    top_k_sampling
)

class TextGenerator:
    def __init__(self,model, tokenizer, device="cpu"):
        self.model=model
        self.tokenizer=tokenizer
        self.device=torch.device(device)

        self.model.to(self.device)


        def generate(
                self,
                prompt,
                max_new_tokens=50,
                strategy="top_k",
                temperature=1.0,
                top_k=10
        ):
            self.model.eval()

            #Convert prompt into token IDs

            token_ids=self.tokenizer.encode(prompt)

            if not token_ids:
                raise ValueError("Prompt must contain at least one token")

            input_ids=torch.tensor(
                [token_ids],
                dtype=torch.long,
                device=self.device
            )
            max_context=self.model.embedding.max_seq_length

            with torch.no_grad():

                for _ in range(max_new_tokens):

                    #Keep only the most recent context tokens

                    context=input_ids[:, -max_context:]

                    #Predict next-token scores
                    logits=self.model(context)

                    #Only the final position predicts the next token

                    next_token_logits=logits[:, -1, :]

                    #Select the next token
                    if strategy == "greedy":
                        next_token = greedy_sampling(next_token_logits)

                    elif strategy == "temperature":
                        next_token = temperature_sampling(next_token_logits, temperature)


                    elif strategy == "top_k":
                        next_token=top_k_sampling(next_token_logits, top_k,temperature=temperature)


                    else:
                        raise ValueError(f"Unknown sampling strategy: {strategy}")


                    #Append the selcted token

                    inputs_ids=torch.cat(input_ids, next_token, dim=-1)

                    #Convert all generated token IDs back to text
                    return self.tokenizer.decode(input_ids[0].tolist())