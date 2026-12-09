import torch
import torch.nn as nn

from src.nexus.neural_network import create_network

def prepare_training_data():
    #Input examples
    x=torch.tensor([
        [1.0,0.0,0.0],
        [2.0,0.0,0.0],
        [3.0,0.0,0.0],
        [4.0,0.0,0.0],
        [5.0,0.0,0.0]
    ])

    #Expected outputs: y=2x+1
    y=torch.tensor([
        [3.0],
        [5.0],
        [7.0],
        [9.0],
        [11.0]
    ])
    return x,y

def train_model(epochs=1000,learning_rate=0.01):
    #Prepare data
    x,y=prepare_training_data()
    #Create neural network
    model=create_network()
    #Define loss function
    loss_function=nn.MSELoss()

    #Create optimizer
    optimizer=torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    #Training loop
    for epoch in range(epochs):

        #1.Clear previous gradients
        optimizer.zero_grad()

        #2.Forward propagations
        predictions=model(x)

        #3.Calculate loss
        loss=loss_function(predictions,y)

        #4.Backpropagation
        loss.backward()

        #5.Update model parameters
        optimizer.step()

        #6.Display training progress
        if (epoch+1)%100==0:
            print(
                f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}"
            )

    return model

def make_predictions(model,value):
    model.eval()
    input_tensor=torch.tensor([float(value),0.0,0.0])
    with torch.no_grad():
        prediction=model(input_tensor)
        return prediction.item()
