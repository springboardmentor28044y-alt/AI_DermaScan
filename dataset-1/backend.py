import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

# --------------------------
# Load model once (cached for performance)
# --------------------------
model = load_model("Final_EfficientNetB0.keras")
labels = ["Clear Skin", "Dark Spots", "Puffy Eyes", "Wrinkles"]

# Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# -------------------------------------------------------
# Image Enhancement Function
# -------------------------------------------------------
def enhance_image(img):
    """
    Enhance image for better model performance.
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization).
    
    Args:
        img: Input image (BGR format)
    
    Returns:
        Enhanced image
    """
    if img is None or img.size == 0:
        print("Warning: Invalid image passed to enhance_image")
        return img
    
    try:
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(lab[:, :, 0])
        
        # Merge channels back
        lab[:, :, 0] = l_channel
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    except Exception as e:
        print(f"Enhancement error: {e}. Returning original image.")
        return img


# -------------------------------------------------------
# Preprocess
# -------------------------------------------------------
def preprocess_face(face_img):
    """
    Preprocess face image for EfficientNetB0 model.
    Converts BGR to RGB and normalizes for model input.
    
    Args:
        face_img: Input face image (BGR format)
    
    Returns:
        Preprocessed image array ready for model prediction
    """
    # Convert BGR to RGB (most models expect RGB)
    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size (224x224)
    face_resized = cv2.resize(face_rgb, (224, 224))
    
    # Apply EfficientNet-specific preprocessing (normalize pixel values)
    face_input = preprocess_input(face_resized.astype(np.float32))
    
    return np.expand_dims(face_input, axis=0)


# -------------------------------------------------------
# Prediction Function
# -------------------------------------------------------
def predict_skin_condition(face_img):
    """
    Predict skin condition from face image.
    
    Args:
        face_img: Input face image (BGR format)
    
    Returns:
        Dictionary containing:
        - label: Predicted skin condition
        - confidence: Confidence percentage
        - probabilities: Dict of all class probabilities
    """
    if face_img is None or face_img.size == 0:
        print("ERROR: Invalid face image")
        return {
            "label": "Unknown",
            "confidence": 0.0,
            "probabilities": {labels[i]: 0.0 for i in range(len(labels))}
        }
    
    try:
        processed = preprocess_face(face_img)
        print(f"  Processed face shape: {processed.shape}")
        
        preds = model.predict(processed, verbose=0)[0]
        print(f"  Raw predictions: {preds}")
        print(f"  Probabilities: {[(labels[i], f'{preds[i]*100:.2f}%') for i in range(len(labels))]}")
        
        max_idx = np.argmax(preds)
        max_confidence = float(np.max(preds) * 100)
        
        print(f"  Predicted: {labels[max_idx]} with {max_confidence:.2f}% confidence")
        
        return {
            "label": labels[max_idx],
            "confidence": max_confidence,
            "probabilities": {labels[i]: float(preds[i] * 100) for i in range(len(labels))}
        }
    except Exception as e:
        print(f"  Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "label": "Error",
            "confidence": 0.0,
            "probabilities": {labels[i]: 0.0 for i in range(len(labels))}
        }


# -------------------------------------------------------
# Annotation Function
# -------------------------------------------------------
def annotate_image(img, x, y, w, h, label, confidence):
    """
    Draw bounding box and label on image.
    
    Args:
        img: Image to annotate
        x, y, w, h: Bounding box coordinates
        label: Predicted label
        confidence: Confidence score
    
    Returns:
        Annotated image
    """
    # Draw bounding box
    cv2.rectangle(img, (x, y), (x + w, y + h), (102, 126, 234), 3)
    
    # Prepare text
    text = f"{label} {confidence:.1f}%"
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.8
    thickness = 2
    
    # Get text size for background
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    
    # Draw semi-transparent background
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (x, y - text_size[1] - 12),
        (x + text_size[0] + 12, y),
        (102, 126, 234),
        -1
    )
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    # Draw text
    cv2.putText(
        img,
        text,
        (x + 6, y - 6),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )
    
    return img


# -------------------------------------------------------
# Main Processing Pipeline
# -------------------------------------------------------
def process_image(img):
    """
    Main image processing pipeline.
    
    Args:
        img: Input image (BGR format)
    
    Returns:
        Tuple of (annotated_image, results_list)
    """
    start_time = time.time()
    
    # Validate input
    if img is None or img.size == 0:
        print("ERROR: Invalid input image")
        return img, []
    
    print(f"\nInput image shape: {img.shape}, dtype: {img.dtype}")
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces with optimized parameters
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.05,      # Smaller = more detections, less missed faces
        minNeighbors=4,        # Lower threshold for better detection
        minSize=(50, 50)       # Smaller minimum to catch more faces
    )
    print(f"Faces detected: {len(faces)}")
    
    results = []
    annotated_img = img.copy()
    
    # Process each detected face
    for idx, (x, y, w, h) in enumerate(faces):
        print(f"\nProcessing face {idx + 1}/{len(faces)}")
        print(f"  Region: x={x}, y={y}, w={w}, h={h}")
        
        # Extract face region
        face_img = img[y:y+h, x:x+w]
        print(f"  Face image shape: {face_img.shape}")
        
        # Predict skin condition
        output = predict_skin_condition(face_img)
        print(f"  Prediction: {output['label']} ({output['confidence']:.2f}%)")
        
        # Annotate image
        annotated_img = annotate_image(
            annotated_img,
            x, y, w, h,
            output['label'],
            output['confidence']
        )
        
        # Store results with bounding box info
        output["box"] = {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        results.append(output)
    
    # Calculate processing time
    total_time = time.time() - start_time
    
    # Logging
    print("\n" + "="*50)
    print("SKIN ANALYSIS REPORT")
    print("="*50)
    print(f"Faces Detected: {len(faces)}")
    print(f"Processing Time: {total_time:.3f}s")
    
    for idx, res in enumerate(results, 1):
        print(f"\nDetection #{idx}")
        print(f"  Condition: {res['label']}")
        print(f"  Confidence: {res['confidence']:.2f}%")
        print(f"  Bounding Box: {res['box']}")
        print(f"  Probabilities:")
        for label, prob in res['probabilities'].items():
            print(f"    - {label}: {prob:.2f}%")
    
    print("="*50 + "\n")
    
    return annotated_img, results