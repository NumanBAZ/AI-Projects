"""
 PCA
"""

from sklearn.datasets import load_iris
    
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#%% 

iris=load_iris()
data=iris.data
feature_names=pd.DataFrame(iris.feature_names)

y=iris.target

data=pd.DataFrame(data,columns=feature_names)

data["sinif"]=y


x=data


#%%

from sklearn.decomposition import PCA

pca=PCA(n_components=2,whiten=True)# Components boyut sayısı whiten= normalization

pca.fit(x)
 
x_pca=pca.transform(x)


print("Varyans değerleri =",pca.explained_variance_ratio_)

print("Değerlerimin yüzde {} 'isini korudum  =",sum(pca.explained_variance_ratio_))

#%% Visualiztion 

#4 boyutlu veriyi 2 boyuta inmiş hali
data["p1"]=x_pca[:,0]
data["p2"]=x_pca[:,1]



plt.scatter(x.p1[x["sinif"]==0],x.p2[x["sinif"]==0],color="Blue")
plt.scatter(x.p1[x["sinif"]==1],x.p2[x["sinif"]==1],color="pink")
plt.scatter(x.p1[x["sinif"]==2],x.p2[x["sinif"]==2],color="purple")
plt.show()
