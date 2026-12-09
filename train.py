from src.nexus.trainer import train_model,make_predictions

#Train the network
model= train_model()
#Try predictions
print("\nTesting the trained model:")
for number in[6,7,8]:
    result=make_predictions(model,number)
    print(
        f"input:{number}, "
        f"prediction:{result:.2f},"
        f"expected:{2*number+1}"

                      
                      
    )