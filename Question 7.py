from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# load data
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# normalize data
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# reshape
x_train = x_train[..., None]
x_test = x_test[..., None]

# build model
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(16, 3, padding = "same", activation = "relu"),
    layers.MaxPool2D(),
    layers.Conv2D(32, 3, padding = "same", activation = "relu"),
    layers.MaxPool2D(),
])

model.add(layers.Flatten())
model.add(layers.Dense(128, activation = "relu"))
model.add(layers.Dropout(0.3))
model.add(layers.Dense(10, activation = "softmax"))

# compile
model.compile(optimizer = "adam", loss = "sparse_categorical_crossentropy", metrics = ["accuracy"])

# train
model.fit(x_train, y_train, validation_split = 0.1, epochs = 15, batch_size = 64)

# predictions
y_prediction = model.predict(x_test)
y_prediction = np.argmax(y_prediction, axis = 1) # picks the class with the highest probability

# confusion matrix
conf_matrix = confusion_matrix(y_test, y_prediction)
print(conf_matrix)

# three misclassified images
count = 0

for i in range(len(x_test)):
    if y_prediction[i] != y_test[i]:
        plt.imshow(x_test[i].reshape(28, 28), cmap = "gray")
        plt.title(f"True: {y_test[i]}, Predicted: {y_prediction[i]}")
        plt.axis("off")
        plt.show()

        count += 1
    if count == 3:
        break

# Brief discussion:
# - One pattern I observed in the misclassifications is that similar clothing items like shirt and t-shirt are often confused by the model
# - One realistic method to improve CNN performance is to train the model with more epochs.