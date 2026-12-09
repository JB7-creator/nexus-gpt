import torch

import torch.nn as nn

class LanguageModelTrainer:

    def __init__ (self,model,learning_rate=0.0003,device="cpu"):

        self.model=model
        self.device = torch.device(device)
        self.model.to(self.device)

        #Measures how far predictions are from targets.
        self.loss_function=nn.CrossEntropyLoss()

        #Updates model parameters using gradients.
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=learning_rate)

        def calculate_loss(self,logits,targets):
            batch_size,sequence_length,vocab_size=logits.shape
            targets=targets.reshape(batch_size*sequence_length)

            #Flatten predictions into (B*T,V)
            logits=logits.reshape(batch_size*sequence_length,vocab_size)

            #Flatten expected tokens into (B*T)
            target=targets.reshape(batch_size*sequence_length)

            loss=self.loss_function(logits,targets)
            return loss

        def train_step(self,input_ids,targets):
            self.model.train()

            input_ids=input_ids.to(self.device)
            targets=targets.to(self.device)

            #Clear old gradients
            self.optimizer.zero_grad()

            #Calculate prediction errors
            logits=self.model(input_ids)
            loss=self.calculate_loss(logits,targets)

            #Backpropagation
            loss.backward()

            #Prevent excessively large gradients from destablizing training
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),max_norm=1.0)

            #Update model parameters
            self.optimizer.step()
            return loss.item()

        def evaluate(self,data_loader):
            self.model.eval()

            total_loss=0.0
            total_batches=0
            with torch.no_grad():
                for input_ids,targets in data_loader:

                    input_ids=input_ids.to(self.device)
                    targets=targets.to(self.device)

                    logits=self.model(input_ids)
                    loss=self.calculate_loss(logits,targets)

                    total_loss+=loss.item()
                    total_batches+=1

                    average_loss=total_loss/max(total_batches,1)
                    return average_loss





