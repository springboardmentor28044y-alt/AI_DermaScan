# 🧑‍⚕️ Dermal Skin Agent
### AI-Based Skin Condition Detection System  
**Infosys Virtual Internship Project**

---

## 📖 Project Overview
The **Dermal Skin Agent** is an AI-driven application designed to automatically detect and classify common skin conditions from facial images.  
The system uses **Deep Learning**, **Computer Vision**, and **Transfer Learning** to analyze facial skin patterns and provide accurate predictions with confidence scores and visual annotations.

This project demonstrates a complete **end-to-end Machine Learning pipeline**, from dataset preparation to web-based deployment, following the structured modules defined by Infosys.

---

## 🎯 Problem Statement
Early detection of skin conditions is important for healthcare and cosmetic analysis.  
Manual examination is time-consuming and requires expert knowledge.

This project aims to:
- Automate skin condition detection
- Reduce dependency on manual inspection
- Provide fast, accurate, and user-friendly predictions

---

## 📂 Dataset Overview
The dataset consists of facial images categorized into **four skin conditions**:

- Clear Skin  
- Dark Spots  
- Puffy Eyes  
- Wrinkles  

### Dataset Characteristics:
- Images vary in lighting, angle, and resolution
- Some classes contain fewer samples (class imbalance)
- Real-world facial variations present

### Key Insights:
- Face detection improves classification accuracy
- Proper preprocessing is critical
- Transfer learning is suitable due to limited data

---

## 🧠 Methodology
The system follows this workflow:

1. Image Upload (UI)
2. Face Detection using Haar Cascade
3. Image Preprocessing
4. Feature Extraction using EfficientNetB0
5. Skin Condition Classification
6. Visualization & Export of Results

---

## ⚙️ Data Preprocessing
- Face extraction using Haar Cascade classifier
- Image resizing to **224 × 224**
- Color normalization using EfficientNet preprocessing
- Background noise reduction

This ensures consistency between training and inference data.

---

## 🔍 Feature Extraction
- **EfficientNetB0** used as feature extractor
- Pretrained on **ImageNet**
- Extracts high-level texture and skin features
- Reduces training time and improves accuracy

---

## 🏗️ Model Architecture
- Base Model: EfficientNetB0
- Transfer Learning approach
- Custom Dense + Dropout layers
- Softmax activation for multi-class classification

### Advantages:
- Lightweight and efficient
- High accuracy with fewer parameters
- Suitable for real-time inference

---

## 📊 Exploratory Data Analysis (EDA)
- Class distribution analysis
- Sample image visualization
- Lighting and quality inspection
- Inter-class similarity understanding

EDA helped in choosing preprocessing and augmentation strategies.

---

## 🧪 Training & Evaluation
- Loss Function: Categorical Cross-Entropy
- Optimizer: Adam
- Metrics: Accuracy
- Validation using unseen images

The trained model shows stable performance on validation data.

---

## 📈 Results
- Accurate predictions for frontal face images
- Inference time < **5 seconds per image**
- Stable confidence scores
- Robust performance in web environment

---

## 🖼️ Visualization
The system displays:
- Bounding box around detected face
- Predicted skin condition label
- Confidence percentage
- Probability distribution for all classes

---

## 🖥️ User Interface
- Developed using **Streamlit**
- Clean and responsive UI
- Image upload support
- Annotated output display
- Download options for CSV and images

---

## 🔗 Backend Pipeline
A modular backend handles:
- Face detection
- Preprocessing
- Model inference
- Bounding box annotation
- Prediction logging

This ensures clean separation between UI and inference logic.

---

## 📤 Export & Logging
Users can download:
- **CSV file** containing predictions, confidence scores, bounding boxes
- **Annotated image** with detection results

Ensures reproducibility and reporting.

---

## 🚧 Challenges Faced
- Face detection failure for side-profile images
- Dataset imbalance
- Lighting variations
- Maintaining accuracy in real-world scenarios

---

## 🔮 Future Scope
- Add more skin condition classes
- Dermatologist recommendation system
- Mobile app deployment
- Real-time video analysis
- Cloud-based API deployment

---

## 🏁 Conclusion
The Dermal Skin Agent successfully demonstrates the application of AI and deep learning in healthcare-related image analysis.  
The project fulfills all objectives defined under the Infosys internship modules and delivers a complete end-to-end solution.

---

## 🛠️ Technologies Used
- Python  
- TensorFlow & Keras  
- OpenCV  
- Streamlit  
- NumPy & Pandas  

---

## 📁 Project Structure
dataset-1/
│
├── clear-skin/
├── dark-spots/
├── puffy-eyes/
├── wrinkles/
│
├── train.py
├── backend.py
├── app.py
├── face_detect.py
├── README.md
└── requirements.txt
## 📁 Dataset Access

Due to GitHub file size limitations, the dataset is hosted on Google Drive.

🔗 **Download Dataset:**  
https://drive.google.com/drive/folders/1kpZ3KLjT1OfLwR6xnM4qCDDyOU6hq7q2?usp=sharing

### Dataset Structure
- clear-skin/
- dark-spots/
- puffy-eyes/
- wrinkles/
- train/
- val/

The dataset contains labeled facial images for skin condition classification.

---

## ▶️ How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt

2.Train the model:

python train.py


3.Run the web application:

streamlit run app.py

## 📸 Application Output

### Uploaded Image
![Uploaded Image](outputs/input_image.png)

### Processed Output with Prediction
![Processed Output](outputs/processed_output.png)

### Prediction Details
- Detected Face with Bounding Box
- Predicted Skin Condition
- Confidence Score
- Probability Distribution


