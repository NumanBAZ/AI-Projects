"""
Desicion Tree
"""


import numpy as np
import pandas as pd
import  matplotlib.pyplot as plt

data=pd.read_csv("decision_tree_regression_data.csv",sep=";",header=None) 


x=data.iloc[:,0].values.reshape(-1,1)
y=data.iloc[:,1].values.reshape(-1,1)

plt.scatter(x,y,color="Blue")

#%% sklearn Desicion Tree

from sklearn.tree import DecisionTreeRegressor

des_reg=DecisionTreeRegressor()
des_reg.fit(x,y)

#%% predict

y_head=des_reg.predict(x)

plt.plot(x,y_head,color="Red")

#%% decision predict

array=np.arange(min(x),max(x),0.01).reshape(-1,1)

y_head2=des_reg.predict(array)

plt.plot(array,y_head2,color="Green")
plt.show()