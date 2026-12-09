import torch
def get_shapes(tensor):
    """Return the dimensions of  a tensor"""
    return tensor.shape

def reshape_tensor(tensor, new_shape):
    """Change tensor shape without changing  its data """
    return tensor.reshape(new_shape)

def transpose_tensor(tensor):
    """Swap the rows and columns of a 2D tensor"""
    return tensor.T

def stack_tensors(a,b):
    """Combine two tensors along new dimension."""
    return torch.stack((a,b))

def concanate_tensors(a,b):
    """Join two tensors along an existing dimension."""
    return torch.cat((a,b),dim=0)


def broadcast_add(tensor,value):
    """Add a value to every element of a tensor."""
    return tensor + value

def create_batch():
    """Create a batch containing three 2D tensors."""
    return torch.randn(3,2,4)




