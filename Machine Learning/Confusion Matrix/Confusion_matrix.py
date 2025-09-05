#y_pred prediction values
#y_true y_test values

import seaborn as sns
from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_true, y_pred)

f,ax=plt.subplots(figsize=(5,5))
sns.heatmap(cm,annot=True,linewidths=0.5,linecolor="red",fmt=".0f",ax=ax)