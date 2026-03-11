import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import pickle

data = pd.read_csv("dataset.csv")

x=data[['study_hour','attendance','prev_mark','assign_mark','sleep_hour']]
y=data['result']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

model=DecisionTreeClassifier()

model.fit(x_train,y_train)
pickle.dump(model,open("model.pkl","wb"))

print("Model trained successfully")