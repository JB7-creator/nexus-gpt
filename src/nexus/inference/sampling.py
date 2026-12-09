import torch


def greedy_sampling(logits: torch.Tensor) -> torch.Tensor:
    """Select the token with the highest score."""
    return torch.argmax(logits, dim=-1, keepdim=True)


def temperature_sampling(
    logits: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Sample a token after scaling logits by the temperature."""
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")

    probabilities = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)
    