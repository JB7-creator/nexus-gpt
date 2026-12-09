import torch


def create_tensor(values):
    """Convert a Python list into a Pytorch tensor."""
    return torch.tensor(values)

def add_tensors(a,b):
    """Add two tensors together."""
    return a+b 

def multiply_tensors(a,b):
    """Multiply two tensors together."""
    return a*b

def matrix_multiply(a,b):
    """Perform matrix multiplication"""
    return torch.matmul(a,b)


def tensor_info(x):
    """Return important information about a tensor."""
    return {
        "shape": tuple(x.shape),
        "dtype": x.dtype,
        "ndim": x.ndim,
        "size": x.numel()
    }
    