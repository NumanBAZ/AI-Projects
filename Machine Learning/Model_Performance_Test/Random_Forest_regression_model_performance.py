"""

 Random Forest Regression Model  Performance

"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("Random_forest_regression_data.csv",sep=";",header=None)

data.columns=["Koltuk","Fiyat"]

x=data.Koltuk.values.reshape(-1,1)
y=data.Fiyat.values.reshape(-1,1)


#%% Random Forest 
from sklearn.ensemble import RandomForestRegressor

Random_reg=RandomForestRegressor(n_estimators=100,random_state=42)#n_enstimators ağaç sayısı, rastgelelik

Random_reg.fit(x,y)

#%% prediction
y_head=Random_reg.predict(x)
#%% Model Performance
from sklearn.metrics import r2_score

r2=r2_score(y,y_head)

print("Modelin R^2 değeri: ",r2)