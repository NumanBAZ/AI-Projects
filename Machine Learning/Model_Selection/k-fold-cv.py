"""

Train- Validation- Test

"""

from sklearn.datasets import load_iris

import numpy as np
import pandas as pd

#%% 

iris=load_iris()

x=iris.data
y=iris.target

#%% Normalization
x = (x-np.min(x))/(np.max(x)-np.min(x))

#%% train-test-split
from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=0.3,random_state=42)
y_test=y_test.reshape(-1,1)

#%% KNN
from sklearn.neighbors import KNeighborsClassifier

knn=KNeighborsClassifier(n_neighbors=3)

#%% K-fold CV K=10
from sklearn.model_selection import cross_val_score

accuracies=cross_val_score(estimator = knn,X=x_train,y=y_train,cv=10)#estimator hangi modeli kullanıcağın
#X ise hangi datayı kullanarak valid elde edicez x_train
print("Modelimin ortalama accury'si =",accuracies.mean())
print("Modelimin standart sapması =",accuracies.std())

#%% 
knn.fit(x_train,y_train)

print("test accuracy:",knn.score(x_test,y_test))

#%% Grid search cross validation

from sklearn.model_selection import GridSearchCV

grid={"n_neighbors":np.arange(1,14)}
knn =KNeighborsClassifier()
knn_cv=GridSearchCV(knn,grid,cv=10)
knn_cv.fit(x,y)

#%% print hyperparameter KNN 

print("en iyi parametre",knn_cv.best_params_)
print("en iyi score",knn_cv.best_score_)



#%% Grid search cros validation with logistic regression
from sklearn.linear_model import LogisticRegression

x=x[:100,:]
y=y[:100]

grid={"C":np.logspace(-3,3,7),"penalty":["l1","l2"]}# L1 =lasso  L2= ridge

lg=LogisticRegression()
lg_cv=GridSearchCV(lg, grid,cv=10)
lg_cv.fit(x_train,y_train)



print("en Logistic regression için iyi parametre",lg_cv.best_params_)
print("en Logistic regression için iyi score",lg_cv.best_score_)


asadf=np.logspace(-3,3,7)










































