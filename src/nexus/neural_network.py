import torch.nn as nn


class NexusNeuron(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        #First transformation
        self.hidden_layer=nn.Linear(
            input_size,
            hidden_size
        )

        #Activation function
        self.activation=nn.LeakyReLU()

        #Final transformation
        self.output_layer=nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):
        x=self.hidden_layer(x)
        x=self.activation(x)
        x=self.output_layer(x)
        return x


def create_network():
    """Create a small neural network."""
    return NexusNeuron(
        input_size=3,
        hidden_size=5,
        output_size=1
    )


def calculate_loss(prediction, target):
    """Measure the difference between predictions and targets."""
    loss_function=nn.MSELoss()
    return loss_function(prediction, target)