import torch

def train_model(trainer, train_loader, validation_loader, epochs=10, checkpoint_manager=None, start_epoch=0):

    history=[]
    for epoch in range(start_epoch,start_epoch+epochs):
        total_loss=0.0
        total_batches=0
        #Trainer phase
        for input_ids, targets in train_loader:
            loss=trainer.train_step(input_ids,targets)
            total_loss+=loss
            total_batches+=1

            average_train_loss=total_loss/max(total_batches,1)

            #Validation phase
            validation_loss =trainer.evaluate(validation_loss)

            history.append({
                "epoch":epoch+1,
                "train_loss":average_train_loss,
                "validation_loss":validation_loss
            })

            current_lr=trainer.optimizer_groups[0]["lr"]

            print(
                f"Epoch:{epoch+1}/{epochs}"
                f"| Train Loss:{average_train_loss:.4f}"
                f"| validation loss:{validation_loss:.4f}"
                f"| Learning Rate:{current_lr:.7f}"
            
            )

            if checkpoint_manager is not None:
                checkpoint_manager.save_checkpoint(
                    trainer=trainer,
                    epoch=epoch+1,
                    train_loss=average_train_loss,
                    validation_loss=validation_loss,
                    filename="latest_checkpoint.pth"
                )

            if validation_loss<best_validation_loss:
                best_validation_loss=validation_loss

                checkpoint_manager.save_checkpoint(
                    trainer=trainer,
                    epoch=epoch+1,
                    train_loss=average_train_loss,
                    validation_loss=validation_loss,
                    filename="best_checkpoint.pth"
                )
                return history

            

           
          
        
