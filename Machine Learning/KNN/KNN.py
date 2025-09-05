"""
K-Nearest Neighbour  Classification

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("data.csv")

data.drop(["id","Unnamed: 32"],axis=1,inplace=True)

data.diagnosis=[1 if i =="M" else 0 for i in data.diagnosis]

M=data[data.diagnosis==1]
B=data[data.diagnosis==0]
#Vizualization redius_mean and area

plt.scatter(M.radius_mean,M.texture_mean,color="Red",alpha=0.8,label="kötü")
plt.scatter(B.radius_mean,B.texture_mean,color="Blue",alpha=0.8,label="iyi")
plt.legend()
plt.show()  

#%%KNN

y=data.diagnosis.values.reshape(-1,1)
x=data.drop(["diagnosis"],axis=1)

x=(x-np.min(x))/(np.max(x)-np.min(x))

#%% 

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=1)

#%% model build

from sklearn.neighbors import KNeighborsClassifier

knn=KNeighborsClassifier(n_neighbors=3)  # k değeri

knn.fit(x_train,y_train)
y_head=knn.predict(x_test)

#%% score

print("KNN score {}".format(knn.score(x_test,y_test)))

#%% best k values

score=[]

for i in range(1,15):
    knn=KNeighborsClassifier(n_neighbors=i)  # k değeri

    knn.fit(x_train,y_train)
    y_head=knn.predict(x_test)
    score.append(knn.score(x_test,y_test))
    
    
plt.plot(range(1,15),score,color="blue")    