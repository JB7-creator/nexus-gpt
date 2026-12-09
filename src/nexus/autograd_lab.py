import torch

def calculate_derivatives():
    """Calculate the derivative of y=x^2 at x=3."""
    x=torch.tensor(3.0, requires_grad=True)
    y=x**2
    y.backward()
    return{
        "output":y.item(),
        "gradient_x":x.grad.item()
    }


def train_parameter():
    """Demonstrate one gradient descent update."""
    weight= torch.tensor(2.0,requires_grad=True)
    target=torch.tensor(10.0)
    learning_rate=0.1
    prediction= weight*3
    loss=(prediction-target)**2
    loss.backward()
    with torch.no_grad():
        weight -= learning_rate*weight.grad
    return {
        "loss":loss.item(),
        "gradient":weight.grad.item(),
        "updated_weight":weight.item()
    }


def demonstrate_graph():
    """Show how PyTorch tracks mathematical operations."""
    x=torch.tensor(5.0,requires_grad=True)
    y=x**2+3*x+2
    return{
        "result":y.item(),
        "operation":str(y.grad_fn)
    }