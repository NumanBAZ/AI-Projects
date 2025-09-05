import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("data.csv")


data.drop(["id","Unnamed: 32"],axis=1,inplace=True)
data.diagnosis=[1 if i =="M" else 0 for i in data.diagnosis]


x=data.drop(["diagnosis"],axis=1)
y=data.diagnosis.values.reshape(-1,1)

#%% Normalization
x=(x-np.min(x))/(np.max(x)-np.min(x)).values

#%% train test split
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

x_train=x_train.T
x_test=x_test.T
y_train=y_train.T
y_test=y_test.T

print("x_train shape  :",x_train.shape)
print("x_test shape  :",x_test.shape)
print("y_train shape  :",y_train.shape)
print("y_test shape  :",y_test.shape)

#%% initialize paramters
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






















