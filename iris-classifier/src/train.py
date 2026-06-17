from sklearn.datasets import load_iris
iris = load_iris()
X = iris.data # shape(150, 4)
y = iris.target # shape (150,)
print(iris.feature_names, iris.target_names)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predictions:",y_pred[:5])
print("True labels:",y_test[:5])

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)

from sklearn.neighbors import KNeighborsClassifier
model_knn = KNeighborsClassifier(n_neighbors=5)
model_knn.fit(X_train, y_train)
y_pred_knn = model_knn.predict(X_test)
print("k-NN accuracy:",accuracy_score(y_test,y_pred_knn))

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(max_depth=3,random_state=42)
model.fit(X_train,y_train)
# Further evaluation here

import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

os.makedirs("outputs", exist_ok=True)

y_pred = model.predict(X_test)

ConfusionMatrixDisplay.from_predictions(y_test,y_pred)
plt.savefig("outputs/confusion_matrix.png")
plt.close()

joblib.dump(model,"outputs/iris_model.pkl") 

print("Confusion matrix and model saved in outputs/")

