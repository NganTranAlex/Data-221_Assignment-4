from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# load dataset
data = load_breast_cancer()

# construct
feature_matrix_X = data.data
target_vector_y = data.target

# 80/20 split
feature_train, feature_test, target_train, target_test = train_test_split(
    feature_matrix_X, target_vector_y, test_size = 0.2, random_state = 42)

# standardize features
scaler = StandardScaler()
feature_train = scaler.fit_transform(feature_train)
feature_test = scaler.transform(feature_test)

# build
model = Sequential([
    Dense(10, activation = "relu"), Dense(1, activation = "sigmoid")])

# compile
model.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

# train
model.fit(feature_train, target_train, epochs = 3)

# report
training_accuracy = model.evaluate(feature_train, target_train)[1]
test_accuracy = model.evaluate(feature_test, target_test)[1]

print("Training Accuracy:", training_accuracy) #
print("Test Accuracy:", test_accuracy)

# Explanation:
# - Feature scaling is necessary because neural networks are sensitive to the scale of input features
# If features have different ranges, the model will not train effectively

# - An epoch is one full pass through the entire training dataset during training.