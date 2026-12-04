from netty import (Layer_Dense, 
                   Activation_ReLU, 
                   Activation_Sigmoid, 
                   Activation_Softmax,
                   Loss_CategoricalCrossentropy,
                   Optimizer_Adam, 
                   Accuracy_Categorical,
                   Layer_Dropout)
from model import Model
from nnfs.datasets import spiral_data



# Create train and test dataset
X, y = spiral_data(samples=1000, classes=3)
X_test, y_test = spiral_data(samples=100, classes=3)
# Reshape labels to be a list of lists
# Inner list contains one output (either 0 or 1)
# per each output neuron, 1 in this case
# y = y.reshape(-1, 1)
# y_test = y_test.reshape(-1, 1)
# Instantiate the model
model = Model()
# Add layers
n_inputs = X.shape[1]
model.add(Layer_Dense(n_inputs, 128, weight_regularizer_l2=5e-4,
bias_regularizer_l2=5e-4))
model.add(Activation_ReLU())
model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(128, 64))
model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(64, 32))
model.add(Activation_ReLU())
model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(32, 16))
model.add(Activation_ReLU())
model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(16, 3))
model.add(Activation_Softmax())
# Set loss, optimizer and accuracy objects
model.set(
loss=Loss_CategoricalCrossentropy(),
optimizer=Optimizer_Adam(decay=5e-7, learning_rate=0.01),
accuracy=Accuracy_Categorical(binary=True)
)
# Finalize the model
model.finalize()
# Train the model
model.train(X, y, validation_data=(X_test, y_test),
epochs=10000, print_every=100, validation_every=500,
early_stop= True)