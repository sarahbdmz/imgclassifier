# IMGCLASSIFIER

**AI image Classifier** built with Streamlit and TensorFlow.  
Supports MobileNetV2, ResNet50, and InceptionV3 for real-time image classification.

## FEATURES

- Upload an image or use your webcam to classify images.
- Multiple pre-trained models: MobileNetV2, ResNet50, InceptionV3.
- Shows top 3 predictions with confidence scores.
- Adjustable softmax temperature for confidence visualization.
- Lightweight and fast, thanks to TensorFlow and caching.

## INSTALLATION

Install the required packages:

```bash
pip install streamlit tensorflow opencv-python Pillow numpy
