import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import classification_report
info = load_diabetes()
print(info)
df = pd.DataFrame(data=info['data'],columns=info['feature_names'])
df['target']=info['target']
print(df.head())
X=df[['age','sex','bmi','bp','s1','s2','s3','s4','s5','s6']]
Y=df['target']
x_train,x_test,y_train,y_test= train_test_split(X,Y,test_size=0.2,random_state=42)
print(x_train.corr())
sns.heatmap(x_train.corr(),annot=True)
plt.show()
model = DecisionTreeRegressor()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
print(classification_report(y_pred,y_test))
import pickle
with open('model.pkl','wb') as file:
    pickle.dump(model,file)