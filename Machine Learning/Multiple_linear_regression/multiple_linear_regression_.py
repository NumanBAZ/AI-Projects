"""

Multiple linear regeression


"""
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt



data=pd.read_csv("multiple_linear_regression_dataset.csv",sep=";")

multi_reg=LinearRegression()

x=data.iloc[:,[0,2]].values
y=data.maas.values.reshape(-1,1)

#%% Multiple linear regression
from sklearn.linear_model import LinearRegression

multi_reg=LinearRegression()
multi_reg.fit(x,y)

#%% b0,b1 and b2

b0=multi_reg.intercept_
b1b2=multi_reg.coef_
array=np.array([[5,35],[10,35]])
multi_reg.predict(array)
