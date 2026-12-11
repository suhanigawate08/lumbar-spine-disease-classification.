import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

# Load trained model
model = load_model("final_lumbar_spine_cnn_model.h5")
print("✅ CNN model loaded")

# Class names (same order as folders)
CLASS_NAMES = ["Normal", "Scoliosis", "Spondylolisthesis"]

# Load test image
IMAGE_PATH = "test.jpg"   # yaha test image rakho
img = load_img(IMAGE_PATH, target_size=(224,224))
img_array = img_to_array(img) / 255.0
input_img = np.expand_dims(img_array, axis=0)

# Prediction
preds = model.predict(input_img)
pred_class = np.argmax(preds)
print("Prediction:", CLASS_NAMES[pred_class])

# Get last convolution layer
last_conv_layer = None
for layer in model.layers[::-1]:
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

# Grad-CAM model
grad_model = tf.keras.models.Model(
    [model.inputs],
    [model.get_layer(last_conv_layer).output, model.output]
)

with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(input_img)
    loss = predictions[:, pred_class]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

conv_outputs = conv_outputs[0]
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)
heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
heatmap = heatmap.numpy()

# Overlay heatmap
img_original = cv2.imread(IMAGE_PATH)
img_original = cv2.resize(img_original, (224,224))
heatmap = cv2.resize(heatmap, (224,224))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img_original, 0.6, heatmap, 0.4, 0)

# Show result
plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
plt.title("Original")
plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Grad-CAM Heatmap")
plt.imshow(heatmap)
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Overlay")
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.show()
