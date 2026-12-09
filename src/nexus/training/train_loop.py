import torch

def train_model(trainer, train_loader, validation_loader, epochs=10, checkpoint_manager=None, start_epoch=0):
    history = []
    best_validation_loss = float("inf")
    total_epochs = start_epoch + epochs

    for epoch in range(start_epoch, total_epochs):
        total_loss = 0.0
        total_batches = 0

        #Training phase
        for input_ids, targets in train_loader:
            loss = trainer.train_step(input_ids, targets)
            total_loss += loss
            total_batches += 1

        average_train_loss = total_loss / max(total_batches, 1)

        #Validation phase
        validation_loss = trainer.evaluate(validation_loader)

        history.append({
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "validation_loss": validation_loss,
        })

        current_lr = trainer.optimizer.param_groups[0]["lr"]

        print(
            f"Epoch: {epoch + 1}/{total_epochs}"
            f" | Train Loss: {average_train_loss:.4f}"
            f" | Validation Loss: {validation_loss:.4f}"
            f" | Learning Rate: {current_lr:.7f}"
        )

        if checkpoint_manager is not None:
            checkpoint_manager.save_checkpoint(
                trainer=trainer,
                epoch=epoch + 1,
                train_loss=average_train_loss,
                validation_loss=validation_loss,
                filename="latest_checkpoint.pth",
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                checkpoint_manager.save_checkpoint(
                    trainer=trainer,
                    epoch=epoch + 1,
                    train_loss=average_train_loss,
                    validation_loss=validation_loss,
                    filename="best_checkpoint.pth",
                )

    return history

            

           
          
        
