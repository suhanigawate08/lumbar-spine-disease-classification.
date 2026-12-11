from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
from PIL import Image, ImageStat
from skimage import feature
from scipy import ndimage
import base64
import io
import os

# Set TensorFlow to use less memory and reduce logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Disable GPU if causing issues (safe no-GPU handling)
try:
    gpu_devices = tf.config.list_physical_devices('GPU')
    if gpu_devices:
        tf.config.set_visible_devices([], 'GPU')
except Exception as e:
    print(f"Warning: Could not disable GPU devices: {e}")

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the trained CNN model
try:
    model = load_model('final_lumbar_spine_cnn_model.h5')
    print("CNN Model loaded successfully!")
    
    # Identify the last convolutional layer for Grad-CAM
    last_conv_layer_name = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break
    
    if last_conv_layer_name:
        grad_model = tf.keras.models.Model(
            [model.inputs], 
            [model.get_layer(last_conv_layer_name).output, model.output]
        )
        print(f"Grad-CAM initialized with layer: {last_conv_layer_name}")
    else:
        grad_model = None
        print("Warning: No Conv2D layer found for Grad-CAM.")
        
except Exception as e:
    print(f"Error loading CNN model: {e}")
    model = None
    grad_model = None


def get_lanczos_resample():
    """Back-compatible PIL resampling filter selector"""
    if hasattr(Image, 'Resampling') and hasattr(Image.Resampling, 'LANCZOS'):
        return Image.Resampling.LANCZOS
    if hasattr(Image, 'LANCZOS'):
        return Image.LANCZOS
    return Image.ANTIALIAS


def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for CNN model prediction - same as training"""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize image to match training size (224x224)
        resample_filter = get_lanczos_resample()
        resized = image.resize(target_size, resample_filter)

        # Convert to numpy array and normalize (0-1 range as in training)
        img_array = np.array(resized, dtype=np.float32) / 255.0

        # Add batch dimension
        processed = np.expand_dims(img_array, axis=0)

        return processed
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None
CLASS_NAMES = ['Normal', 'Scoliosis', 'Spondylolisthesis']

def extract_features(image):
    """Extract comprehensive features from spine X-ray images"""
    try:
        # Convert to grayscale for analysis
        if image.mode != 'L':
            gray = image.convert('L')
        else:
            gray = image

        # Convert to numpy array
        img_array = np.array(gray, dtype=np.float32)

        features = []

        # 1. Basic statistical features
        stat = ImageStat.Stat(gray)
        features.extend([
            stat.mean[0],      # Mean pixel value
            stat.stddev[0],    # Standard deviation
            stat.median[0],    # Median pixel value
            stat.rms[0],       # RMS value
        ])

        # 2. Image dimensions and shape features
        height, width = img_array.shape
        features.extend([
            width,             # Image width
            height,            # Image height
            width / height,    # Aspect ratio
            width * height,    # Total pixels
        ])

        # 3. Edge detection features (Canny edges)
        edges = feature.canny(img_array, sigma=1.0)
        edge_pixels = np.sum(edges)
        features.extend([
            edge_pixels,                    # Total edge pixels
            edge_pixels / (width * height), # Edge density
        ])

        # 4. Texture features using GLCM (Gray Level Co-occurrence Matrix)
        # Reduce image size for GLCM computation
        resample_filter = get_lanczos_resample()
        small_img = Image.fromarray(img_array).resize((64, 64), resample_filter)
        small_array = np.array(small_img)

        # Calculate GLCM
        glcm = feature.graycomatrix(small_array, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                   levels=256, symmetric=True, normed=True)

        # Extract GLCM features
        contrast = feature.graycoprops(glcm, 'contrast').mean()
        dissimilarity = feature.graycoprops(glcm, 'dissimilarity').mean()
        homogeneity = feature.graycoprops(glcm, 'homogeneity').mean()
        energy = feature.graycoprops(glcm, 'energy').mean()
        correlation = feature.graycoprops(glcm, 'correlation').mean()

        features.extend([contrast, dissimilarity, homogeneity, energy, correlation])

        # 5. Local Binary Patterns (LBP) features
        lbp = feature.local_binary_pattern(small_array, P=8, R=1, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
        features.extend(lbp_hist)

        # 6. Histogram features
        hist, _ = np.histogram(img_array.ravel(), bins=32, density=True)
        features.extend(hist)

        # 7. Morphological features (skeleton analysis for spine structure)
        # Binary threshold
        thresh = np.where(img_array > np.mean(img_array), 1, 0)

        # Skeletonize to get spine structure
        skeleton = ndimage.binary_erosion(thresh, iterations=2)
        skeleton_pixels = np.sum(skeleton)

        features.extend([
            skeleton_pixels,                    # Skeleton pixels
            skeleton_pixels / (width * height), # Skeleton density
        ])

        # 8. Vertical projection (spine alignment analysis)
        vertical_proj = np.sum(thresh, axis=1)
        vert_std = np.std(vertical_proj)
        vert_mean = np.mean(vertical_proj)
        vert_max = np.max(vertical_proj)

        features.extend([
            vert_std,      # Vertical projection std (curvature measure)
            vert_mean,     # Vertical projection mean
            vert_max,      # Vertical projection max
        ])

        # 9. Horizontal projection (vertebral body analysis)
        horizontal_proj = np.sum(thresh, axis=0)
        horiz_std = np.std(horizontal_proj)
        horiz_mean = np.mean(horizontal_proj)

        features.extend([
            horiz_std,     # Horizontal projection std
            horiz_mean,    # Horizontal projection mean
        ])

        # Convert to numpy array and ensure no NaN values
        feature_array = np.array(features, dtype=np.float32)
        feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0)

        return feature_array.reshape(1, -1)

    except Exception as e:
        print(f"Error extracting features: {e}")
        # Return basic features as fallback
        try:
            stat = ImageStat.Stat(gray)
            basic_features = [
                stat.mean[0], stat.stddev[0], stat.median[0],
                image.width, image.height, image.width / image.height
            ]
            return np.array(basic_features).reshape(1, -1)
        except:
            # Ultimate fallback
            return np.array([0.5, 0.1, 128, 224, 224, 1.0]).reshape(1, -1)

def generate_gradcam_base64(processed_img, original_img, class_idx):
    """Generates a Grad-CAM heatmap and returns it as a base64 string"""
    if grad_model is None:
        return None
        
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(processed_img)
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
    heatmap = heatmap.numpy()

    # Resize and overlay
    img_bgr = cv2.cvtColor(np.array(original_img.resize((224, 224))), cv2.COLOR_RGB2BGR)
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)
    
    # Encode to base64
    _, buffer = cv2.imencode('.jpg', overlay)
    base64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{base64_str}"


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get image data from request
        data = request.get_json()

        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400

        # Decode base64 image (support with/without data URI prefix)
        image_data = data['image']
        if ',' in image_data:
            _, image_data = image_data.split(',', 1)

        try:
            image_bytes = base64.b64decode(image_data)
        except Exception:
            return jsonify({'error': 'Image data is not valid base64'}), 400

        # Convert to PIL Image
        image = Image.open(io.BytesIO(image_bytes))

        if image is None:
            return jsonify({'error': 'Invalid image data'}), 400

        # Preprocess image for CNN
        processed_img = preprocess_image(image)

        if processed_img is None:
            return jsonify({'error': 'Image preprocessing failed'}), 500

        # Make prediction with CNN model
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500

        predictions = model.predict(processed_img, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])

        # Get class name
        predicted_class = CLASS_NAMES[predicted_class_idx]

        # Get precautions based on prediction
        precautions = get_precautions(predicted_class)

        # Generate Explainability Heatmap
        heatmap_base64 = generate_gradcam_base64(processed_img, image, predicted_class_idx)

        result = {
            'disease': predicted_class,
            'confidence': round(confidence * 100, 1),
            'severity': get_severity(predicted_class),
            'precautions': precautions,
            'heatmap': heatmap_base64,
            'all_predictions': {
                class_name: round(float(pred), 3)
                for class_name, pred in zip(CLASS_NAMES, predictions[0])
            }
        }

        return jsonify(result)

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_type': 'CNN (TensorFlow/Keras)',
        'classes': CLASS_NAMES,
        'input_shape': str(model.input_shape) if model else None
    })

def get_precautions(disease):
    """Get precautions based on disease type"""
    precautions_map = {
        'Normal': ['Maintain correct posture', 'Exercise regularly', 'Healthy diet'],
        'Scoliosis': ['Wear supportive brace if recommended', 'Physical therapy', 'Avoid heavy lifting', 'Regular check-ups'],
        'Spondylolisthesis': ['Rest and avoid strenuous activity', 'Pain management', 'Surgical consultation if severe', 'Core strengthening exercises']
    }
    return precautions_map.get(disease, ['Consult with a healthcare professional'])

def get_severity(disease):
    """Get severity level based on disease type"""
    severity_map = {
        'Normal': 'normal',
        'Scoliosis': 'moderate',
        'Spondylolisthesis': 'severe'
    }
    return severity_map.get(disease, 'unknown')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)