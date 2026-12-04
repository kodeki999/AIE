import os
import urllib
import urllib.request
from zipfile import ZipFile

URL = 'https://nnfs.io/datasets/fashion_mnist_images.zip'
FILE = 'fashion_mnist_images.zip'
FOLDER = 'fashion_mnist_images'


if not os.path.isfile(FILE):
    print(f'downloading {URL} and saving as file {FILE}')
    urllib.request.urlretrieve(URL, FILE)

if not os.path.isdir(FOLDER):
    print('unzipping images ...')
    with ZipFile(FILE) as zip_images:
        zip_images.extractall(FOLDER)

print('READY!')

