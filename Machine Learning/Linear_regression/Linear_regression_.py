"""
import data and first look
visualization
drop some columns
change type columns
build models

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#import data

data=pd.read_csv("linear_regression_data.csv",sep=";")

x=data.deneyim.values.reshape(-1,1)
y=data.maas.values.reshape(-1,1)

#Visualization

plt.scatter(x,y,color="red")
plt.xlabel("Deneyim")
plt.ylabel("Maas")


#%% Sklearn Model building
from sklearn.linear_model import LinearRegression

linear_reg=LinearRegression()
linear_reg.fit(x,y)

#%% b0 and b1

b0=linear_reg.predict([[0]]) # doğrunun y ekseni ile temas ettiği nokta  y_head= b1 * x + b0
print("b0: ",b0)
b0_1=linear_reg.intercept_ # sklearn direkt olarak x=0 noktasındaki y değerini veren fonksiyon
print("b0_1: ",b0_1)

b1=linear_reg.coef_ #b1 eğimdi doğrunun eğimiydi
print("b1: ",b1)

#%% y_head 

#y_head=linear_reg.predict([[x]])

array=np.array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]).reshape(-1,1)

y_head=linear_reg.predict(array)

plt.plot(array,y_head,color="blue")
plt.show()