import netty
import numpy as np
import pickle
import copy

class Model:

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def set(self, *, loss=None, optimizer=None, accuracy=None):
        if loss is not None:
            self.loss = loss
        if optimizer is not None:
            self.optimizer = optimizer
        if accuracy is not None:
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

        if self.loss is not None:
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

    def _calculate_steps(self, batch_size, dataset_size):
        steps = dataset_size // batch_size
        if dataset_size % batch_size != 0:
            steps += 1 
        return steps

    def _batching(self, batch_size, step, x, y):

        if batch_size is None:
            batch_x = x
            batch_y = y
        else:
            batch_size = int(batch_size)
            step = int(step)

            if batch_size <= 0:
                raise ValueError("batch_size deve essere maggiore di zero")

            first_idx = step * batch_size
            last_idx = min((step + 1) * batch_size, len(x))

            batch_x = x[first_idx:last_idx]
            batch_y = y[first_idx:last_idx]

        return batch_x, batch_y

    def get_parameters(self):
        parameters = []

        for layer in self.trainable_layers:
            parameters.append(layer.get_parameters())

        return parameters

    def set_parameters(self, parameters):
        for parameter, layer in zip(parameters, self.trainable_layers):
            layer.set_parameters(*parameter)

    def evaluate(self, x_val, y_val, *, batch_size = None):

        validation_steps = 1

        if batch_size is not None:
            validation_steps = self._calculate_steps(
                batch_size, len(x_val)
            )
        
        self.loss.new_pass()
        self.accuracy.new_pass()
        for step in range(validation_steps):
            batch_val_x, batch_val_y = self._batching(
                batch_size, step, x_val, y_val
            )
            # Forward pass (no dropout / training updates)
            output = self.forward(
                batch_val_x,
                training=False
            )
            # Calculate validation loss
            self.loss.calculate(output, batch_val_y)
            # Predictions and accuracy
            predictions = self.output_layer_activation.prediction(
                output
            )
            self.accuracy.calculate(
                predictions,
                batch_val_y
            )
        # Accumulated validation metrics
        validation_loss = self.loss.calculate_accumulated()
        validation_accuracy = self.accuracy.calculate_accumulated()
        return validation_loss, validation_accuracy

    def predict(self, x, *, batch_size = None):

        steps = 1

        if batch_size is not None:
            steps = self._calculate_steps(
                batch_size, len(x)
            )

        output = []

        for step in range(steps):
            if batch_size is None:
                batch_x = x
            else:
                first_idx = step*batch_size
                last_idx = (step+1) * batch_size
                batch_x = x[first_idx:last_idx]
            
            # Forward pass (no dropout / training updates)
            output.append(self.forward(
                batch_x,
                training=False
            ))

        return output

    def train(self, x, y, *,
              early_stop=False,
              batch_size=None,
              early_stop_precision=0.001,
              early_stop_rate_update=5,
              epochs=1,
              print_every=1,
              validation_data=None,
              validation_every=1):

        # Number of training steps
        train_steps = 1
        validation_steps = 1



        if batch_size is not None:
            train_steps = int(self._calculate_steps(batch_size, len(x)))


        if early_stop and validation_data is None:
            raise ValueError("Early stopping requires validation_data.")

        # Initialize accuracy
        self.accuracy.init(y)

        # Early stopping initialization
        last_val_loss = None
        strike = 0

        # Training loop
        for epoch in range(1, epochs + 1):

            self.loss.new_pass()
            self.accuracy.new_pass()

            # --------------------------------
            # TRAINING
            # --------------------------------


            for step in range(train_steps):

                batch_x, batch_y = self._batching(
                    batch_size, step, x, y
                )

                # Forward pass
                output = self.forward(batch_x, training=True)

                # Calculate loss
                data_loss, regularization_loss = self.loss.calculate(
                    output,
                    batch_y,
                    include_regularization=True
                )

                loss = data_loss + regularization_loss

                # Predictions and accuracy
                predictions = self.output_layer_activation.prediction(output)

                self.accuracy.calculate(predictions, batch_y)

                # Backward pass
                self.backward(output, batch_y)

                # Update parameters
                self.optimizer.pre_update_params()

                for layer in self.trainable_layers:
                    self.optimizer.update_params(layer)

                self.optimizer.post_update_params()

            # --------------------------------
            # TRAINING SUMMARY
            # --------------------------------

            epoch_data_loss, epoch_regularization_loss = (
                self.loss.calculate_accumulated(
                    include_regularization=True
                )
            )

            epoch_loss = epoch_data_loss + epoch_regularization_loss
            epoch_accuracy = self.accuracy.calculate_accumulated()

            if epoch % print_every == 0:
                print(
                    f"Epoch: {epoch} | "
                    f"Loss: {epoch_loss:.3f} | "
                    f"Accuracy: {epoch_accuracy:.4f}"
                )

            # --------------------------------
            # VALIDATION
            # --------------------------------

            if (
                validation_data is not None
                and epoch % validation_every == 0
            ):

                validation_loss, validation_accuracy = self.evaluate(*validation_data, batch_size=batch_size)


                print(
                    f"Validation | "
                    f"Loss: {validation_loss:.3f} | "
                    f"Accuracy: {validation_accuracy:.4f}"
                )

                # --------------------------------
                # EARLY STOPPING
                # --------------------------------

                if early_stop:

                    if last_val_loss is not None:

                        threshold = (
                            abs(last_val_loss) * early_stop_precision
                        )

                        # Check whether validation loss improved
                        if validation_loss < last_val_loss - threshold:
                            strike = 0
                        else:
                            strike += 1

                        if strike >= early_stop_rate_update:

                            print(
                                f"Early stopping at epoch {epoch} | "
                                f"Validation loss: {validation_loss:.3f}"
                            )

                            return
                    last_val_loss = validation_loss

    def save_parameters(self, path):

        with open(path, 'wb') as f:
            pickle.dump(self.get_parameters(), f)

    def load_parameters(self, path):

        with open(path, 'rb') as f:
            self.set_parameters(pickle.load(f))

    def save(self, path):
        model = copy.deepcopy(self)
        model.loss.new_pass()
        model.accuracy.new_pass()
        model.input_layer.__dict__.pop('output', None)
        model.loss.__dict__.pop('dinputs', None)

        for layer in model.layers:
            for proprieties in ['inputs', 'output', 'dinputs','dweights', 'dbiases']:
                layer.__dict__.pop(proprieties, None)

        with open(path, 'wb') as f:
            pickle.dump(model, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model