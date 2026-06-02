import pandas as pd

data = pd.read_csv("creditcard.csv")

#first 5 rows of dataset
#pd.options.display.max_columns = None
#print(data.head())

#last 5 rows of dataset
#print(data.tail())

#shape - no. of rows and columns
#data.shape
#print("Number of Rows",data.shape[0])
#print("Number of Rows",data.shape[1])
#print(data.info())

#null values in ds
#print(data.isnull().sum())

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
data['Amount']=sc.fit_transform(pd.DataFrame(data['Amount']))

data = data.drop(['Time'],axis=1)
print(data.head)

#s=data.duplicated().any()
#print(s)
#data = data.drop_duplicates()
#print(data.shape)

print(data['Class'].value_counts())

import seaborn as sns
import matplotlib.pyplot as plt
sns.countplot(data=data, x='Class')

plt.title("Credit Card Fraud Class Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Count")
plt.xticks([0, 1], ['Normal', 'Fraud'])

plt.savefig("class_distribution.png")
plt.show()

# Separate input features and output label
X = data.drop('Class', axis=1)
y = data['Class']

# Split dataset into training and testing data
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)



# Logistic Regression model
from sklearn.linear_model import LogisticRegression

log = LogisticRegression(max_iter=1000)

# Train the model
log.fit(X_train, y_train)

y_pred1 = log.predict(X_test)
from sklearn.metrics import accuracy_score
print("Accuracy Score = ",accuracy_score(y_test,y_pred1))

from sklearn.metrics import precision_score,recall_score,f1_score
print("Precision Score = ",precision_score(y_test,y_pred1))

print("Recall Score = ",recall_score(y_test,y_pred1))

print("f1 Score = ",f1_score(y_test,y_pred1))

#to handle imbalanced datasets we use undersampling and oversampling

#undersampling
normal = data[data['Class']==0]
fraud = data[data['Class']==1]

print(normal.shape)
print(fraud.shape)

normal_sample=normal.sample(n=473)
print(normal_sample.shape)

new_data = pd.concat([normal_sample,fraud],ignore_index=True)
print(new_data['Class'].value_counts())

print(new_data.head)

X = new_data.drop('Class', axis=1)
y = new_data['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

from sklearn.linear_model import LogisticRegression

log = LogisticRegression(max_iter=1000)

# Train the model
log.fit(X_train, y_train)
y_pred1 = log.predict(X_test)

print("Accuracy Score = ",accuracy_score(y_test,y_pred1))

print("Precision Score = ",precision_score(y_test,y_pred1))

print("Recall Score = ",recall_score(y_test,y_pred1))

print("f1 Score = ",f1_score(y_test,y_pred1))

print("----------------------------------------------------------------------")

#decision tree classifier
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier()

dt.fit(X_train, y_train)

y_pred2 = dt.predict(X_test)

print("Accuracy Score = ",accuracy_score(y_test,y_pred2))

print("Precision Score = ",precision_score(y_test,y_pred2))

print("Recall Score = ",recall_score(y_test,y_pred2))

print("f1 Score = ",f1_score(y_test,y_pred2))

#random forest classifier
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier()
rf.fit(X_train,y_train)
y_pred3 = rf.predict(X_test)
print("----------------------------------------------------------------------")
print("Accuracy Score = ",accuracy_score(y_test,y_pred3))

print("Precision Score = ",precision_score(y_test,y_pred3))

print("Recall Score = ",recall_score(y_test,y_pred3))

print("f1 Score = ",f1_score(y_test,y_pred3))

import pandas as pd
from sklearn.metrics import accuracy_score

final_data = pd.DataFrame({
    'Models': ['LR', 'DT', 'RF'],
    'ACC': [
        accuracy_score(y_test, y_pred1) * 100,
        accuracy_score(y_test, y_pred2) * 100,
        accuracy_score(y_test, y_pred3) * 100
    ]
})

print(final_data)

import seaborn as sns
import matplotlib.pyplot as plt

sns.barplot(x='Models', y='ACC', data=final_data)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.show()

#oversampling
X = data.drop('Class', axis=1)
y = data['Class']
print(X.shape)
print(y.shape)

from imblearn.over_sampling import SMOTE
X_res,y_res = SMOTE().fit_resample(X,y)
print(y_res.value_counts())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res,
    test_size=0.20,
    random_state=42
)

#logistic regression after oversampling

log = LogisticRegression()
log.fit(X_train,y_train)
y_pred1 = log.predict(X_test)
print("----------------------------------------------------------------------")
print("Accuracy Score = ",accuracy_score(y_test,y_pred1))

print("Precision Score = ",precision_score(y_test,y_pred1))

print("Recall Score = ",recall_score(y_test,y_pred1))

print("f1 Score = ",f1_score(y_test,y_pred1))

#decision tree classifier after oversampling
dt = DecisionTreeClassifier()
dt.fit(X_train,y_train)
y_pred2 = dt.predict(X_test)
print("----------------------------------------------------------------------")
print("Accuracy Score = ",accuracy_score(y_test,y_pred2))

print("Precision Score = ",precision_score(y_test,y_pred2))

print("Recall Score = ",recall_score(y_test,y_pred2))

print("f1 Score = ",f1_score(y_test,y_pred2))

#randomforest after oversampling
rf = RandomForestClassifier()
rf.fit(X_train,y_train)
y_pred3 = rf.predict(X_test)
print("----------------------------------------------------------------------")
print("Accuracy Score = ",accuracy_score(y_test,y_pred3))

print("Precision Score = ",precision_score(y_test,y_pred3))

print("Recall Score = ",recall_score(y_test,y_pred3))

print("f1 Score = ",f1_score(y_test,y_pred3))

final_data = pd.DataFrame({
    'Models': ['LR', 'DT', 'RF'],
    'ACC': [
        accuracy_score(y_test, y_pred1) * 100,
        accuracy_score(y_test, y_pred2) * 100,
        accuracy_score(y_test, y_pred3) * 100
    ]
})

print(final_data)

#save the model

from sklearn.ensemble import RandomForestClassifier
import joblib

rf1 = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

rf1.fit(X_res, y_res)

joblib.dump(rf1, "credit_card_model.pkl")

print("Model saved successfully!")

model = joblib.load("credit_card_model.pkl")

pred = model.predict([[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]])

if pred[0] == 0:
    print("NORMAL TRANSACTION")
else:
    print("FRAUDULENT TRANSACTION")