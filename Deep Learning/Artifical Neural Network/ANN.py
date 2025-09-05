import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

x_l =np.load("X.npy")
y_l =np.load("Y.npy")

img_size=64
plt.subplot(1,2,1)
plt.imshow(x_l[260].reshape(img_size,img_size))
plt.axis("off")
plt.subplot(1,2,2)
plt.imshow(x_l[900].reshape(img_size,img_size))
plt.axis("off")

#%% create the zero and one array

x=np.concatenate((x_l[204:409],x_l[822:1027]),axis=0)
z=np.zeros(205)
o=np.ones(205)
y=np.concatenate((z,o),axis=0).reshape(x.shape[0],1)
print("x shape :",x.shape)
print("y shape :", y.shape)

#%% train test split
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.15,random_state=42)
number_of_train=x_train.shape[0]
number_of_test=x_test.shape[0]

#%% Transpoze
x_train_flatten = x_train.reshape(number_of_train,x_train.shape[1]*x_train.shape[2])
x_test_flatten = x_test .reshape(number_of_test,x_test.shape[1]*x_test.shape[2])
print("X train flatten",x_train_flatten.shape)
print("X test flatten",x_test_flatten.shape)

x_train = x_train_flatten.T
x_test = x_test_flatten.T
y_train = y_train.T
y_test = y_test.T
print("x train: ",x_train.shape)
print("x test: ",x_test.shape)
print("y train: ",y_train.shape)
print("y test: ",y_test.shape)


#%% Model building
def sigmoid(z):
    y_head = 1/(1+np.exp(-z))
    return y_head

def initialize_parameters_and_layer_sizes_NN(x_train,y_train):
    parameters={"weight1":np.random.randn(3,x_train.shape[0])*0.1,
                "bias1"  :np.zeros((3,1)),
                "weight2":np.random.randn(y_train.shape[0],3)*0.1,
                "bias2"  :np.zeros((y_train.shape[0],1))}
    
    return parameters

def forward_propagation_NN(x_train,parameters):
    
    z1=np.dot(parameters["weight1"],x_train)+parameters["bias1"]
    A1=np.tanh(z1)
    z2=np.dot(parameters["weight2"],A1)+parameters["bias2"]
    A2=sigmoid(z2)
    
    cache = {"Z1": z1,
             "A1": A1,
             "Z2": z2,
             "A2": A2}
    return A2,cache
    
    
    

def compute_cost_NN(A2,y,parameters):
    logprobs = np.multiply(np.log(A2),y)
    cost = -np.sum(logprobs)/y.shape[1]
    return cost

def backward_propagation_NN(parameters, cache,x,y):

    dZ2 = cache["A2"]-y
    dW2 = np.dot(dZ2,cache["A1"].T)/x.shape[1]
    db2 = np.sum(dZ2,axis =1,keepdims=True)/x.shape[1]
    dZ1 = np.dot(parameters["weight2"].T,dZ2)*(1 - np.power(cache["A1"], 2))
    dW1 = np.dot(dZ1,x.T)/x.shape[1]
    db1 = np.sum(dZ1,axis =1,keepdims=True)/x.shape[1]
    grads = {"dweight1": dW1,
             "dbias1": db1,
             "dweight2": dW2,
             "dbias2": db2}
    return grads


def update_parameters_NN(parameters,grads,learning_rate=0.01):
    parameters={"weight1":parameters["weight1"]-learning_rate*grads["dweight1"],
                "bias1":parameters["bias1"]-learning_rate*grads["dbias1"],
                "weight2":parameters["weight2"]-learning_rate*grads["dweight2"],
                "bias2":parameters["bias2"]-learning_rate*grads["dbias2"],
                }
    return parameters

def predict_NN(parameters,x_test):
    
    A2,cache=forward_propagation_NN(x_test, parameters)
    y_prediction=np.zeros((1,x_test.shape[1]))
    

    for i in range(A2.shape[1]):
        
        if A2[0,i]<=0.5:
            y_prediction[0,i]=0
            
        else :
            y_prediction[0,i]=1
        
        return y_prediction    
            
        
def two_layer_neural_network(x_train, y_train,x_test,y_test, num_iterations):
    cost_list = []
    index_list = []
    #initialize parameters and layer sizes
    parameters = initialize_parameters_and_layer_sizes_NN(x_train, y_train)
    
    for i in range(0, num_iterations):
         # forward propagation
        A2, cache = forward_propagation_NN(x_train,parameters)
        # compute cost
        cost = compute_cost_NN(A2, y_train, parameters)
         # backward propagation
        grads = backward_propagation_NN(parameters, cache, x_train, y_train)
         # update parameters
        parameters = update_parameters_NN(parameters, grads)
        
        if i % 100 == 0:
            cost_list.append(cost)
            index_list.append(i)
            print ("Cost after iteration %i: %f" %(i, cost))
    plt.plot(index_list,cost_list)
    plt.xticks(index_list,rotation='vertical')
    plt.xlabel("Number of Iterarion")
    plt.ylabel("Cost")
    plt.show()
    
    # predict
    y_prediction_test = predict_NN(parameters,x_test)
    y_prediction_train = predict_NN(parameters,x_train)

    # Print train/test Errors
    print("train accuracy: {} %".format(100 - np.mean(np.abs(y_prediction_train - y_train)) * 100))
    print("test accuracy: {} %".format(100 - np.mean(np.abs(y_prediction_test - y_test)) *100))
    return parameters

two_layer_neural_network(x_train, y_train,x_test,y_test, num_iterations=2500)











































