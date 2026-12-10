import os 
import cv2
import numpy as np



def load_dataset(dataset, path):

    x = []
    y = []

    dataset_path = os.path.join(path, dataset)

    for label in os.listdir(dataset_path):

        label_path = os.path.join(dataset_path, label)

        if not os.path.isdir(label_path):
            continue

        for file in os.listdir(label_path):

            image_path = os.path.join(label_path, file)

            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is not None:
                x.append(image)
                y.append(label)

    return np.array(x), np.array(y, dtype=np.uint8)



# def load_dataset(dataset, path):
    
#     labels = os.listdir(os.path.join(path, dataset))
    
#     x = []
#     y = []
    
#     for label in labels:
#         for file in os.listdir(os.path.join(path, dataset, label)):
#             image = cv2.imread(os.path.join(
#                     path, dataset, label, file
#                     ), cv2.IMREAD_UNCHANGED)

#             x.append(image)
#             y.append(label)

#     return np.array(x), np.array(y, dtype='uint8')

def create_data(path):
    x,y = load_dataset('train', path)
    x_test,y_test = load_dataset('test', path)

    return x, y, x_test, y_test


def preprocessing(path):
    X, Y, x, y = create_data(path)

    X = (X.astype(np.float32) - 127.5) / 127.5
    x = (x.astype(np.float32) - 127.5) / 127.5
    X = X.reshape(X.shape[0], -1)
    x = x.reshape(x.shape[0], -1)

    return X, Y, x, y

def shuffling(x, y):
    keys = np.array(range(x.shape[0]))
    np.random.shuffle(keys)
    return x[keys], y[keys]




    
    
