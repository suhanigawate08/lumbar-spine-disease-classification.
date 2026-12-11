import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Load model
model = tf.keras.models.load_model('final_lumbar_spine_cnn_model.h5')
print('Model loaded')

# Test with Scoliosis image
image_path = 'dataset/ImagesOriginalSize/ScolFinal/N1, Rt TAIS, F, 15 yrs.jpg'
image = Image.open(image_path).convert('RGB').resize((224, 224))
img_array = np.array(image, dtype=np.float32) / 255.0
img_array = np.expand_dims(img_array, axis=0)

predictions = model.predict(img_array, verbose=0)
print('Scoliosis image predictions:', predictions[0])
print('Predicted class index:', np.argmax(predictions[0]))
print('Class names: ["Normal", "Scoliosis", "Spondylolisthesis"]')

# Test with Spondylolisthesis image
image_path2 = 'dataset/ImagesOriginalSize/SpondFinal/N1, Olisthesis L5-S1, F, 34 yrs.jpg'
image2 = Image.open(image_path2).convert('RGB').resize((224, 224))
img_array2 = np.array(image2, dtype=np.float32) / 255.0
img_array2 = np.expand_dims(img_array2, axis=0)

predictions2 = model.predict(img_array2, verbose=0)
print('\nSpondylolisthesis image predictions:', predictions2[0])
print('Predicted class index:', np.argmax(predictions2[0]))

# Test with Normal image
image_path3 = 'dataset/ImagesOriginalSize/NormalFinal/N1,N,40,M_1_0.jpg'
image3 = Image.open(image_path3).convert('RGB').resize((224, 224))
img_array3 = np.array(image3, dtype=np.float32) / 255.0
img_array3 = np.expand_dims(img_array3, axis=0)

predictions3 = model.predict(img_array3, verbose=0)
print('\nNormal image predictions:', predictions3[0])
print('Predicted class index:', np.argmax(predictions3[0]))