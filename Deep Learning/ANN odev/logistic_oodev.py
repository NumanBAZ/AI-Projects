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

def initialize_parameters_weight_and_bias(diamension):
    
    w=np.full((diamension,1),0.01)
    b=0.0
    
    return w,b

def sigmoid(z):
    
    y_head=1/(1+np.exp(-z))
    return y_head

#%% forward backward propagation

def forward_backward_propagation(w,b,x_train,y_train):
    
    #forward propagation
    z=np.dot(w.T,x_train)+b
    y_head=sigmoid(z)
    loss=-y_train*np.log(y_head)-(1-y_train)*np.log(1-y_head)    
    cost= (np.sum(loss))/x_train.shape[1]#cost normalization
    
    #backward propagation
    derivative_weight=(np.dot(x_train,((y_head-y_train).T)))/x_train.shape[1]
    derivative_bias  = np.sum(y_head-y_train)/x_train.shape[1]
    gradients={"derivative_weight":derivative_weight,"derivative_bias":derivative_bias}
    
    return cost,gradients

#%% update parameters 

def update(w,b,x_train,y_train,learning_rate,number_of_iterarion):
    
    cost_list=[]
    cost_list2=[]
    index = []
    
    for i in range(number_of_iterarion):
        cost,gradients=forward_backward_propagation(w,b,x_train,y_train)
        cost_list.append(cost)
         
        w = w - learning_rate*gradients["derivative_weight"]
        b = b - learning_rate*gradients["derivative_bias"]
        
        if i%10==0:
            cost_list2.append(cost)
            index.append(i)
            print("Cost after iteration %i: %f"%(i,cost))
        
    parameters={"weight":w,"bias":b}
    
    #Visualization
    plt.plot(index,cost_list2,color="red")
    plt.xticks(index,rotation="vertical")
    plt.xlabel("Number of itteration")
    plt.ylabel("Cost")    
    plt.show()
    
    return parameters,gradients,cost_list
    
#%% implementing prediction  
def prediction(w,b,x_test):

    z=np.dot(w.T,x_test)+b    
    y_head=sigmoid(z)
    y_prediction=np.zeros((1,x_test.shape[1]))
    
    for i in range(y_head.shape[1]):
        
        if y_head[0,i]<=0.5:
            y_prediction[0,i]=0
        else:
            y_prediction[0,i]=1
            
    return y_prediction

#%% Logistic Regression

def logistic_regression(x_train,x_test,y_train,y_test,learning_rate,num_of_iter):
    
    diamension=x_train.shape[0]
    
    w,b= initialize_parameters_weight_and_bias(diamension)
    
    parameters,gradienst,cost_list= update(w, b, x_train, y_train, learning_rate, num_of_iter)

    y_prediction=prediction(parameters["weight"],parameters["bias"],x_test)
    
    print("test accuracy: {} % ".format(100-np.mean(np.abs(y_prediction-y_test))*100))
    
    
#%% Model run

logistic_regression(x_train, x_test, y_train, y_test, learning_rate=3, num_of_iter=300)    
    
    

    
                
            
            
    






































