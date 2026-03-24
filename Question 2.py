from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# load dataset
data = load_breast_cancer()

# construct
feature_matrix_X = data.data
target_vector_y = data.target

# 80/20 train test split with stratification
features_train, features_test, target_train, target_test = train_test_split(
    feature_matrix_X, target_vector_y, test_size = 0.2, stratify = target_vector_y, random_state = 42)

# train model
model = DecisionTreeClassifier(criterion = "entropy", random_state = 42)
model.fit(features_train, target_train)

# training and test accuracy
train_accuracy = model.score(features_train, target_train)
test_accuracy = model.score(features_test, target_test)

print(f"Train accuracy: {train_accuracy}") # 1.0
print(f"Test accuracy: {test_accuracy}") # 0.912

# Explanation:
# - Entropy in decision trees represents the level of uncertainty or impurity in a dataset
# A model with mixed classes has high entropy, while a pure one has low entropy

# - The training accuracy shows slightly higher value than the test accuracy, which results in overfitting
