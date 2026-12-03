import os

_URL = 'https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip'
path_to_zip = tf.keras.utils.get_file('cats_and_dogs.zip', origin=_URL, extract=True)

# Programmatically find 'cats_and_dogs_filtered' inside the extraction base
base_dir = os.path.dirname(path_to_zip)
PATH = os.path.join(base_dir, 'cats_and_dogs_filtered')

if not os.path.exists(PATH):
    # If it is extracted differently, look for it
    for root, dirs, files in os.walk(base_dir):
        if 'cats_and_dogs_filtered' in dirs:
            PATH = os.path.join(root, 'cats_and_dogs_filtered')
            break

train_dir = os.path.join(PATH, 'train')
validation_dir = os.path.join(PATH, 'validation')

BATCH_SIZE = 32
IMG_SIZE = (160, 160)

train_dataset = tf.keras.utils.image_dataset_from_directory(train_dir,
                                                            shuffle=True,
                                                            batch_size=BATCH_SIZE,
                                                            image_size=IMG_SIZE)
