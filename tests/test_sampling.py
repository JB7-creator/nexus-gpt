import pytest
import torch

from src.nexus.inference.sampling import greedy_sampling, temperature_sampling


def test_greedy_sampling_returns_highest_scoring_token():
    logits = torch.tensor([[0.1, 0.9, 0.2], [0.8, 0.1, 0.3]])

    result = greedy_sampling(logits)

    assert torch.equal(result, torch.tensor([[1], [0]]))


def test_temperature_sampling_samples_from_scaled_logits():
    logits = torch.tensor([[0.0, -100.0], [-100.0, 0.0]])

    result = temperature_sampling(logits, temperature=0.5)

    assert torch.equal(result, torch.tensor([[0], [1]]))


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_temperature_sampling_rejects_nonpositive_temperature(temperature):
    with pytest.raises(ValueError, match="temperature must be greater than 0"):
        temperature_sampling(torch.tensor([[1.0, 0.0]]), temperature)
