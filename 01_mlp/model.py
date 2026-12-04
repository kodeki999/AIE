import netty
import numpy as np
class Model:

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss, optimizer, accuracy):
        self.loss = loss
        self.optimizer = optimizer
        self.accuracy = accuracy

    def finalize(self):
        # Create and set the input layer
        self.input_layer = netty.Layer_Input()
        
        # Count all the objects
        layer_count = len(self.layers)

        self.trainable_layers = []
        
        # Iterate the objects
        for i in range(layer_count):
            #
            #  If it's the first layer,
            # the previous layer object is the input layer
            if i == 0:
                self.layers[i].prev = self.input_layer
                self.layers[i].next = self.layers[i+1]
            
            # All layers except for the first and the last
            elif i < layer_count - 1:
                self.layers[i].prev = self.layers[i-1]
                self.layers[i].next = self.layers[i+1]
            
            # The last layer - the next object is the loss
            else:
                self.layers[i].prev = self.layers[i-1]
                self.layers[i].next = self.loss
                self.output_layer_activation = self.layers[i]

            if hasattr(self.layers[i], 'weights'):
                self.trainable_layers.append(self.layers[i])

        self.loss.remember_trainable_layers(self.trainable_layers)
        if isinstance(self.layers[-1], netty.Activation_Softmax) and \
        isinstance(self.loss, netty.Loss_CategoricalCrossentropy):
            # Create an object of combined activation
            # and loss functions
            self.softmax_classifier_output = \
            netty.Activation_Softmax_Loss_CategoricalCrossentropy()   

    def forward(self, x, training=True):

        self.input_layer.forward(x, training=training)

        for layer in self.layers:
            layer.forward(layer.prev.output, training=training)
        
        return layer.output 

    def backward(self, output, y):

        self.loss.backward(output, y)
        if self.softmax_classifier_output is not None:
            self.softmax_classifier_output.backward(output, y)
            
            self.layers[-1].dinputs = \
            self.softmax_classifier_output.dinputs
            
            for layer in reversed(self.layers[:-1]):
                layer.backward(layer.next.dinputs)
            return

        
        for layer in reversed(self.layers):
            layer.backward(layer.next.dinputs)

    def train(self,  x, y, *,early_stop = False,  early_stop_precision = 0.001, early_stop_rate_update=5, epochs=1, print_every = 1, validation_data = None, validation_every = 1):

        self.accuracy.init(y)
        if early_stop:
            last_val_loss = 2
            strike = 0

        for epoch in range(1, epochs+1):
            # Perform the forward pass
            output = self.forward(x, training=True)
            # Calculate loss
            data_loss, regularization_loss = \
            self.loss.calculate(output, y)
            loss = data_loss + regularization_loss
            # Get predictions and calculate an accuracy
            predictions = self.output_layer_activation.prediction(
            output)
            accuracy = self.accuracy.calculate(predictions, y)



            self.backward(output, y)
            self.optimizer.pre_update_params()
            for layer in self.trainable_layers:
                self.optimizer.update_params(layer)
            self.optimizer.post_update_params()

            if not epoch % print_every:
                print(f"Epoch: {epoch} | Loss: {loss:.2f} | Accuracy: {accuracy:.4f}")

            if validation_data is not None and not epoch % validation_every:
                # For better readability
                X_val, y_val = validation_data

                # Perform the forward pass
                output = self.forward(X_val, training=False)

                # Calculate the loss
                loss, _ = self.loss.calculate(output, y_val)

                # Get predictions and calculate an accuracy
                predictions = self.output_layer_activation.prediction(
                output)

                accuracy = self.accuracy.calculate(predictions, y_val)
                # Print a summary
                
                if early_stop: 

                    print(f'last loss: {last_val_loss:.3f}')
                    threshold = loss * early_stop_precision
                    early_stop_condition = loss + threshold > last_val_loss
                    last_val_loss = loss

                    if early_stop_condition:
                        strike += 1
                    else :
                        strike = 0

                    if strike == early_stop_rate_update:
                        print(f'early stop, ' +
                        f'threshold: {threshold:.3f} |'
                        f'loss: {loss:.3f} | ' + 
                        f'acc: {accuracy:.3f}') 
                        return
                        
                                        
                print(f'validation, ' +
                f'loss: {loss:.3f} | ' + 
                f'acc: {accuracy:.3f}') 