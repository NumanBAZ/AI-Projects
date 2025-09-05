"""
K-Means_clustering
"""

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

#%%create dataset

x1=np.random.normal(25,5,1000)
y1=np.random.normal(25,5,1000)

x2=np.random.normal(55,5,1000)
y2=np.random.normal(60,5,1000)

x3=np.random.normal(55,5,1000)
y3=np.random.normal(15,5,1000)

x=np.concatenate((x1,x2,x3),axis=0)
y=np.concatenate((y1,y2,y3),axis=0)



dic={"x":x,"y":y}


data=pd.DataFrame(dic)

plt.scatter(data.x,data.y)

plt.scatter(x1,y1)
plt.scatter(x2,y2)
plt.scatter(x3,y3)
plt.show()

#%% Clustering

from sklearn.cluster import KMeans

wcss=[]

for i in range(1,15):
    kmeans=KMeans(n_clusters=i)
    kmeans.fit(data)
    wcss.append(kmeans.inertia_)#her bir K değeri için wcss bul
    
plt.plot(range(1,15),wcss)
    
#%% predict

knn=KMeans(n_clusters=3)
a=knn.fit_predict(data)


data["label"]=a

plt.scatter(data.x[data.label==0],data.y[data.label==0],color="red")
plt.scatter(data.x[data.label==1],data.y[data.label==1],color="blue")
plt.scatter(data.x[data.label==2],data.y[data.label==2],color="yellow")
plt.scatter(knn.cluster_centers_[:,0],knn.cluster_centers_[:,1],color="black")
plt.show()



































