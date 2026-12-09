import torch

from src.nexus.tensor_lab import(
    create_tensor,
    add_tensors,
    multiply_tensors,
    matrix_multiply,
    tensor_info
)
#1. Create tensors 
a=create_tensor([1,2,3])
b=create_tensor([4,5,6])
  
print("Tensor A:", a)
print("Tensor B:", b)


#2.Addition of tensors
print("\nAddition:")
print(add_tensors(a,b))

#3. Elements-wise multiplication
print("\nElement-wise multiplication:")
print(multiply_tensors(a,b))

#4. Matrix multiplication 
matrix_a=torch.tensor([[1,2],[3,4]])
matrix_b=torch.tensor([[5,6],[7,8]])

print("\nMatrix multiplication:")
print(matrix_multiply(matrix_a,matrix_b))

#5.Tensor information
print("\nTensor information:")
print(tensor_info(matrix_a))
