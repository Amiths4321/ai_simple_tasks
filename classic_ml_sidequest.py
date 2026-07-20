from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. LOAD DATASET (Supervised Learning)
# Features (X): 4 flower measurements (Sepal Length, Sepal Width, Petal Length, Petal Width)
# Target (y): Flower species class (0: Setosa, 1: Versicolor, 2: Virginica)
iris = load_iris()
X, y = iris.data, iris.target

print(f"Dataset Shape: {X.shape} (150 flower samples, 4 features each)")

# 2. TRAIN / TEST SPLIT
# We hold out 30% of the data to evaluate how well the model generalizes to unseen inputs.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training Set Size: {len(X_train)} | Test Set Size: {len(X_test)}\n")

# 3. MODEL 1: LOGISTIC REGRESSION (Linear Classifier)
# Logistic regression uses a logistic function to estimate class probabilities.
log_reg = LogisticRegression(max_iter=200, random_state=42)
log_reg.fit(X_train, y_train)

train_acc_log = accuracy_score(y_train, log_reg.predict(X_train))
test_acc_log = accuracy_score(y_test, log_reg.predict(X_test))

print("--- MODEL 1: LOGISTIC REGRESSION ---")
print(f"Training Accuracy : {train_acc_log * 100:.2f}%")
print(f"Test Accuracy     : {test_acc_log * 100:.2f}%")

# 4. MODEL 2: DECISION TREE (Demonstrating Overfitting)
# An unconstrained decision tree splits until every training sample is perfectly isolated.
# Setting max_depth=None lets it memorize noise in the training set.
overfitted_tree = DecisionTreeClassifier(max_depth=None, random_state=42)
overfitted_tree.fit(X_train, y_train)

# Pruned decision tree restricts depth to force generalization.
pruned_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
pruned_tree.fit(X_train, y_train)

print("\n--- MODEL 2: DECISION TREE (OVERFITTING DEMO) ---")
print(f"Unconstrained Tree (Deep)   -> Train Acc: {accuracy_score(y_train, overfitted_tree.predict(X_train))*100:.1f}% | Test Acc: {accuracy_score(y_test, overfitted_tree.predict(X_test))*100:.1f}%")
print(f"Pruned Tree (max_depth=2)   -> Train Acc: {accuracy_score(y_train, pruned_tree.predict(X_train))*100:.1f}% | Test Acc: {accuracy_score(y_test, pruned_tree.predict(X_test))*100:.1f}%")

# 5. DETAILED CLASSIFICATION REPORT
print("\n--- DETAILED TEST REPORT (LOGISTIC REGRESSION) ---")
print(classification_report(y_test, log_reg.predict(X_test), target_names=iris.target_names))