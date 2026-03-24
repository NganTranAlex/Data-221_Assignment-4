from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix

# load dataset
data = load_breast_cancer()

# construct
feature_matrix_X = data.data
target_vector_y = data.target

# 80/20 split
feature_train, feature_test, target_train, target_test = train_test_split(
    feature_matrix_X, target_vector_y, test_size = 0.2, random_state = 42)

# decision tree classifier model
tree_model = DecisionTreeClassifier(criterion = "entropy", max_depth = 3, random_state = 42)
tree_model.fit(feature_train, target_train)

predict_tree = tree_model.predict(feature_test)
conf_matrix_tree = confusion_matrix(target_test, predict_tree)

print("Decision Tree Confusion Matrix")
print(conf_matrix_tree)
print()

# neural network model
scaler = StandardScaler()
feature_train_scaled = scaler.fit_transform(feature_train)
feature_test_scaled = scaler.transform(feature_test)

neural_model = Sequential([
    Dense(10, activation = "relu"), Dense(1, activation = "sigmoid")])

neural_model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

neural_model.fit(feature_train_scaled, target_train, epochs = 3)

predict_neural = neural_model.predict(feature_test_scaled)
predict_neural = (predict_neural > 0.5).astype(int)
# converts probabilities into true/false for readability

conf_matrix_neural = confusion_matrix(target_test, predict_neural)

print("Neural Network Model Confusion Matrix")
print(conf_matrix_neural)

# Answer:
# - I would prefer the neural network model for this task since it can learn more complex patterns and can achieve better performance than the other.

# Decision tree:
# Advantage: easy to interpret
# Limitation: can overfit the training data

# Neural network:
# Advantage: can model complex relationships and achieve high accuracy
# Limitation: harder to interpret, requires more computation

