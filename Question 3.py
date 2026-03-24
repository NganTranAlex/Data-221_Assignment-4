from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# load dataset
data = load_breast_cancer()

# construct
feature_matrix_X = data.data
target_vector_y = data.target

# 80/20 split
features_train, features_test, target_train, target_test = train_test_split(
    feature_matrix_X, target_vector_y, test_size = 0.2, random_state = 42)

# train model
model = DecisionTreeClassifier(criterion = "entropy", max_depth = 5, random_state = 42)
model.fit(features_train, target_train)

# train and test accuracy
train_accuracy = model.score(features_train, target_train)
test_accuracy = model.score(features_test, target_test)

print(f"Train Accuracy: {train_accuracy}")
print(f"Test Accuracy: {test_accuracy}")

# display five most important features according to model
importance = list(model.feature_importances_)
names = list(data.feature_names) # turn into list for modifying

print()
print("Top 5 important features:")
for i in range(5):
    max_value = max(importance) # find the highest important value
    index = importance.index(max_value)
    # find the index of the highest important value
    # use the index to get feature name

    print(names[index])

    importance[index] = -1
    # after printing the top features, replace with -1 so that it won't pick the same feature again

# Brief discussion:
# - Controlling model complexity helps reduce overfitting
# A very deep tree can memorize the training data, which gives very high training accuracy but weaker test performance
# By limiting with max_depth, the tree becomes simpler and generalizes better

# - Feature importance improves interpretability because it shows which variables the model relies on most when predicting
# This helps us know which features are most influential within the model