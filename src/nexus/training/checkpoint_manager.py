from pathlib import Path
import torch


class CheckpointManager:

    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, trainer, epoch, train_loss, validation_loss, filename="latest_checkpoint.pt"):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }
        scheduler = getattr(trainer, "scheduler", None)
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()

        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, trainer, filename="latest_checkpoint.pt"):
        checkpoint_path = self.checkpoint_dir / filename

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found")

        #Only load checkpoint file you trust to avoid security threats.
        checkpoint = torch.load(checkpoint_path, map_location=trainer.device, weights_only=True)

        trainer.model.load_state_dict(checkpoint["model_state_dict"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        scheduler = getattr(trainer, "scheduler", None)
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        print(f"Resumed from epoch: {checkpoint['epoch']}")
        return checkpoint
        

