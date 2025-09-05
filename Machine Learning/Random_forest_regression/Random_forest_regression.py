
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("Random_forest_regression_data.csv",sep=";",header=None)

data.columns=["Koltuk","Fiyat"]

x=data.Koltuk.values.reshape(-1,1)
y=data.Fiyat.values.reshape(-1,1)

plt.scatter(x,y,color="blue")

#%% Random Forest 
from sklearn.ensemble import RandomForestRegressor

Random_reg=RandomForestRegressor(n_estimators=5,random_state=42)#n_enstimators ağaç sayısı, rastgelelik

Random_reg.fit(x,y)

#%% prediction

y_head=Random_reg.predict([[7.8]])

#%% Visualization

array=np.arange(min(x),max(x),0.01).reshape(-1,1)

y_head=Random_reg.predict(array)
 

plt.plot(array,y_head,color="Red")
plt.show()

#%% 