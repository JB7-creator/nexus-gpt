import torch
import torch.nn as nn

class ResidualAdd(nn.Module):
    def __init__(self):
        super().__init__()

        def forward(self,original_input,transformed_input):

            #Preserve the original information.
            return original_input+transformed_input

        class LayerNormalization(nn.Module):

            def __init__(self,embedding_dim):
                super().__init__()


                self.normalization=nn.LayerNorm(embedding_dim)

                def forward(self,x):
                    return self.normalization(x)
                

        

            
        

