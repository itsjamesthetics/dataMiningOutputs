'''
    Developed by: James Ald Y. Teves
    BS CS - IV
    Silliman University
    Date: January 16, 2026

    Instructor: Dr. Chester Cofino
    Classification: Making Sense of Data Mining Outputs
'''
#Import important libraries to be used in the project
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay, accuracy_score

#Read the dataset
df = pd.read_csv("heart.csv")

#Check the headers and rows
print("Shape (rows, cols):", df.shape)
print(df.head())
print(df.isnull().sum())          # missing values check
print("Duplicates:", df.duplicated().sum())

#Prepare X and Y
X = df.drop(columns=["target"])
y = df["target"]

#Train and Split Strategy
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

#Build model pipeline (Scaling + Logistic Regression)
clf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, random_state=42))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Visualization: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix – Classification Result")
plt.show()