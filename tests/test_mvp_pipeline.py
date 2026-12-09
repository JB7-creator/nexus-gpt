import torch

from src.nexus.data.bpe_tokenizer import BPETokenizer
from src.nexus.data.dataset import LanguageModelDataset, create_dataloader
from src.nexus.inference.sampling import greedy_sampling, temperature_sampling
from src.nexus.model.feed_forward import FeedForward
from src.nexus.model.gpt import NexusGpt
from src.nexus.model.multi_head_attention import (
    MultiHeadAttention,
    MultiHeadSelfAttention,
)
from src.nexus.model.normalization import LayerNormalization, ResidualAdd
from src.nexus.model.self_attention import SelfAttention
from src.nexus.model.transformer_block import TransformerBlock
from src.nexus.training.checkpoint_manager import CheckpointManager
from src.nexus.training.language_model_trainer import LanguageModelTrainer
from src.nexus.training.train_loop import train_model


def test_self_attention_output_shape_and_causal_mask():
    attn = SelfAttention(embedding_dim=16)
    x = torch.randn(2, 6, 16)
    output, weights = attn(x)

    assert output.shape == (2, 6, 16)
    assert weights.shape == (2, 6, 6)
    # Upper triangle (future tokens) must have zero attention weight
    upper = torch.triu(weights, diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper))


def test_multi_head_attention_output_shape_and_causal_mask():
    attn = MultiHeadSelfAttention(embedding_dim=16, num_heads=4)
    assert isinstance(attn, MultiHeadAttention)

    x = torch.randn(2, 6, 16)
    output, weights = attn(x)

    assert output.shape == (2, 6, 16)
    assert weights.shape == (2, 4, 6, 6)
    upper = torch.triu(weights, diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper))


def test_feed_forward_normalization_and_transformer_block():
    ff = FeedForward(embedding_dim=16, expansion_factor=4)
    norm = LayerNormalization(embedding_dim=16)
    res = ResidualAdd()
    block = TransformerBlock(embedding_dim=16, num_heads=4, dropout=0.0)

    x = torch.randn(2, 5, 16)
    ff_out = ff(x)
    assert ff_out.shape == (2, 5, 16)
    assert norm(res(x, ff_out)).shape == (2, 5, 16)

    block_out, weights = block(x)
    assert block_out.shape == (2, 5, 16)
    assert weights.shape == (2, 4, 5, 5)


def test_nexus_gpt_mvp_training_checkpoint_and_generation(tmp_path):
    torch.manual_seed(42)

    corpus = (
        "Nexus GPT learns language patterns.\n"
        "Transformers predict the next token.\n"
        "Attention connects related words.\n"
        "Training updates model weights.\n"
    )
    tokenizer = BPETokenizer()
    tokenizer.fit(corpus, num_merges=30)
    token_ids = tokenizer.encode(corpus)

    seq_len = 8
    dataset = LanguageModelDataset(token_ids, sequence_length=seq_len)
    train_loader = create_dataloader(dataset, batch_size=4, shuffle=False)
    val_loader = create_dataloader(dataset, batch_size=4, shuffle=False)

    model = NexusGpt(
        vocab_size=tokenizer.vocabulary_size(),
        embedding_dim=32,
        max_seq_length=seq_len,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )
    trainer = LanguageModelTrainer(model, learning_rate=1e-2, device="cpu")
    ckpt_manager = CheckpointManager(checkpoint_dir=tmp_path / "checkpoints")

    history = train_model(
        trainer=trainer,
        train_loader=train_loader,
        validation_loader=val_loader,
        epochs=3,
        checkpoint_manager=ckpt_manager,
    )

    assert len(history) == 3
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert (tmp_path / "checkpoints" / "latest_checkpoint.pth").exists()
    assert (tmp_path / "checkpoints" / "best_checkpoint.pth").exists()

    # Verify checkpoint reload works cleanly
    reloaded = ckpt_manager.load_checkpoint(trainer, filename="best_checkpoint.pth")
    assert reloaded["epoch"] >= 1

    # Verify inference / sampling on the trained MVP model
    prompt_ids = torch.tensor([token_ids[:seq_len]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits, attentions = model(prompt_ids, return_attentions=True)
    assert logits.shape == (1, seq_len, tokenizer.vocabulary_size())
    assert len(attentions) == 2

    next_greedy = greedy_sampling(logits[:, -1, :])
    next_temp = temperature_sampling(logits[:, -1, :], temperature=0.8)
    assert next_greedy.shape == (1, 1)
    assert next_temp.shape == (1, 1)
