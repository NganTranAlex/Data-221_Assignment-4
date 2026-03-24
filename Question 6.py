from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers, models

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

# test accuracy
test_loss, test_acc = model.evaluate(x_test, y_test, verbose = 0)

print("Test loss:", test_loss)
print("Test accuracy:", test_acc)

# Explanation:
# - CNNs are generally preferred over fully connected networks for image data because they can learn spatial patterns,
# such as edges and shapes directly from pixels

# - The convolution layer is learning important features like edges, textures, patterns that help classify different clothing items.