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

data=pd.read_csv("polynomial_regression_data.csv",sep=";")

#colums rename
data.columns=["Fiyat","Hız"]


# data.drop(data["Fiyat"],axis=0,inplace=True) wrongs colums drop

x=data.Fiyat.values.reshape(-1,1)
y=data.Hız.values.reshape(-1,1)

plt.scatter(x, y,color="Red")
plt.xlabel("Fiyat")
plt.ylabel("Hız")


#%% Linear Regression test
from sklearn.linear_model import LinearRegression

lin_reg=LinearRegression()
lin_reg.fit(x,y)
y_head=lin_reg.predict(x)

plt.plot(x,y_head,color="green")

#%% Polynomial Regression

from sklearn.preprocessing import PolynomialFeatures

poly_reg=PolynomialFeatures(degree=4)
x_poly=poly_reg.fit_transform(x,y)


#%% Poly-Linear fit

linear_reg=LinearRegression()
linear_reg.fit(x_poly,y)



#%% Prediction

y_head2=linear_reg.predict(x_poly)
plt.plot(x,y_head2,color="BLue",label="poly")
plt.show()





