from data_processing.data_loading import *
from concurrent.futures import ProcessPoolExecutor
import copy
import pandas as pd
import torch
from torch import nn, optim
import random

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

def create_dna(
    num_layer=None,
    neu_layer=None,
    drop_out_=None,
    learningR=None,
    optimizer=None,
    batch_size=None,
    epoch=None,
    init_weight=None,
    l2=None):

    opt_list = [
        optim.RMSprop,
        optim.Adagrad,
        optim.Adam,
        optim.AdamW,
        optim.SGD
    ]


    numslayer = [3, 6, 8, 10, 12]
    num_neuron = [16, 32, 64, 128, 256, 512]
    batch_sizes = [8, 16, 32, 64, 128]
    epochs = [100, 150, 250, 500, 750, 1000, 2500]
    dropout = [0.1, 0.25, 0.5, 0.6]
    lr = [0.01, 0.001, 0.0001, 0.00001, 0.000001]
    init_w = [1, 0.1, 0.01, 0.001, 0.0001]
    l2_reg = [0.5, 5e-3, 5e-5, 05e-7, 5e-9]

    dna = {
        'num_layer': num_layer if num_layer is not None else random.choice(numslayer),
        'neu_layer': neu_layer if neu_layer is not None else random.choice(num_neuron),
        'drop_out_': drop_out_ if drop_out_ is not None else random.choice(dropout),
        'learningR': learningR if learningR is not None else random.choice(lr),
        'optimizer': optimizer if optimizer is not None else random.choice(opt_list),
        'batch_size': batch_size if batch_size is not None else random.choice(batch_sizes),
        'epoch': epoch if epoch is not None else random.choice(epochs),
        'init_weight': init_weight if init_weight is not None else random.choice(init_w),
        'l2': l2 if l2 is not None else random.choice(l2_reg)
    }

    return dna

class NeuralNetwork(nn.Module):

    def __init__(self, seed):
        super(NeuralNetwork, self).__init__()
        self.model = nn.Sequential()
        torch.manual_seed(seed)

        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    def add_layer(self, layer):
        self.model.append(layer)

    def set(self, *, loss=None, optimizer=None, scheduler=None):
        if loss is not None:
            self.loss = loss
        if optimizer is not None:
            self.optimizer = optimizer

        if scheduler is not None:
            self.scheduler = scheduler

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

    def forward(self, x):
        return self.model(x)


    def train_loop(self, x, y, epochs, device=None, batch_size=None,print_every=1):
        self.to(device)
        train_steps = 1
        validation_steps = 1

        if batch_size is not None:
            train_steps = int(self._calculate_steps(batch_size, len(x)))
        
        for epoch in range(1, epochs + 1):
            self.train()
            print(f"Epoch {epoch}/{epochs}")
            for step in range(train_steps):

                batch_x, batch_y = self._batching(
                    batch_size, step, x, y
                )
                pred = self(batch_x)
                loss = self.loss(pred, batch_y)


                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                
            if self.scheduler is not None:
                self.scheduler.step()

            if epoch % print_every == 0:
                print(
                    f"Epoch: {epoch} | "
                    f"Loss: {loss:.3f} | "
                    f"Accuracy: {(pred.argmax(dim=1) == batch_y).float().mean():.3f}"
                )

    def evaluate(self, x, y, batch_size=None):
        self.eval()
        eval_steps = 1
        if batch_size is not None:
            eval_steps = int(self._calculate_steps(batch_size, len(x)))

        total_loss = 0.0
        total_correct = 0

        with torch.no_grad():
            for step in range(eval_steps):
                batch_x, batch_y = self._batching(
                    batch_size, step, x, y
                )
                pred = self(batch_x)
                loss = self.loss(pred, batch_y)
                total_loss += loss.item()

                _, predicted_labels = torch.max(pred, 1)
                total_correct += (predicted_labels == batch_y).sum().item()

        avg_loss = total_loss / eval_steps
        accuracy = total_correct / len(x)

        return avg_loss, accuracy   


class C_NeuralNetwork(nn.Module):

    def __init__(self, seed):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.model = nn.Sequential()
        torch.manual_seed(seed)

        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    def add_layer(self, layer):
        self.model.append(layer)

    def set(self, *, loss=None, optimizer=None, scheduler=None):
        if loss is not None:
            self.loss = loss
        if optimizer is not None:
            self.optimizer = optimizer

        if scheduler is not None:
            self.scheduler = scheduler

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

    def forward(self, x):
        return self.model(x)


    def train_loop(self, x, y, epochs, device=None, batch_size=None,print_every=1):
        self.to(device)
        train_steps = 1
        validation_steps = 1

        if batch_size is not None:
            train_steps = int(self._calculate_steps(batch_size, len(x)))
        
        for epoch in range(1, epochs + 1):
            self.train()
            print(f"Epoch {epoch}/{epochs}")
            for step in range(train_steps):

                batch_x, batch_y = self._batching(
                    batch_size, step, x, y
                )
                pred = self(batch_x)
                loss = self.loss(pred, batch_y)


                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                
            if self.scheduler is not None:
                self.scheduler.step()

            if epoch % print_every == 0:
                print(
                    f"Epoch: {epoch} | "
                    f"Loss: {loss:.3f} | "
                    f"Accuracy: {(pred.argmax(dim=1) == batch_y).float().mean():.3f}"
                )

    def evaluate(self, x, y, batch_size=None):
        self.eval()
        eval_steps = 1
        if batch_size is not None:
            eval_steps = int(self._calculate_steps(batch_size, len(x)))

        total_loss = 0.0
        total_correct = 0

        with torch.no_grad():
            for step in range(eval_steps):
                batch_x, batch_y = self._batching(
                    batch_size, step, x, y
                )
                pred = self(batch_x)
                loss = self.loss(pred, batch_y)
                total_loss += loss.item()

                _, predicted_labels = torch.max(pred, 1)
                total_correct += (predicted_labels == batch_y).sum().item()

        avg_loss = total_loss / eval_steps
        accuracy = total_correct / len(x)

        return avg_loss, accuracy   
