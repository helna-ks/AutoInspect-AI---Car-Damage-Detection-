# 🚗 AutoInspect AI – Car Damage Detection Using YOLO11

## 📌 Project Overview

AutoInspect AI is a computer vision project developed to automatically detect and classify different types of car damage from images using the YOLO11s object detection model.

The system identifies damaged regions in vehicle images, classifies the damage type, and highlights the detected areas using bounding boxes with confidence scores.

The project focuses on improving detection performance through dataset exploration, annotation validation, data augmentation, and model evaluation.

## 🎯 Damage Categories

The model detects six types of car damage:

- Dent
- Scratch
- Crack
- Glass Shatter
- Lamp Broken
- Tire Flat

## 🛠️ Technologies Used

- Python
- YOLO11s
- Ultralytics
- PyTorch
- OpenCV
- Albumentations
- KaggleHub
- NumPy
- Matplotlib
- Google Colab

## 📂 Dataset

**Dataset:** CARDD (Car Damage Detection)

The project uses the CARDD dataset, which contains vehicle images with YOLO-format bounding box annotations.

The dataset is divided into three subsets:

- Training Set
- Validation Set
- Testing Set

The dataset contains six damage categories, with an imbalance in the number of samples across classes.

## ⚙️ Project Workflow

### 1. Environment Setup
- Installed the required libraries and dependencies.
- Imported the necessary Python packages.
- Checked GPU availability for model training.

### 2. Dataset Collection and Exploration
- Downloaded the CARDD dataset from Kaggle.
- Explored the dataset structure and configuration.
- Analyzed image and annotation files.
- Examined class distribution.
- Visualized sample images with bounding box annotations.

### 3. Data Validation
- Checked annotation file structure.
- Validated class IDs and bounding box coordinates.
- Identified potential annotation issues.
- Analyzed the distribution of damage categories.

### 4. Data Augmentation
- Applied Albumentations to generate additional training samples.
- Used image transformations such as flipping, rotation, scaling, brightness and contrast adjustments.
- Updated bounding box annotations along with image transformations.
- Focused on improving the representation of minority damage categories.

### 5. Dataset Balancing
- Analyzed class imbalance in the training dataset.
- Generated additional samples for underrepresented damage categories.
- Combined original and augmented training images.
- Prepared the final dataset configuration for YOLO training.

### 6. Model Training
- Selected the pretrained YOLO11s model.
- Fine-tuned the model using the prepared car damage dataset.
- Used Google Colab GPU for accelerated training.
- Saved the best-performing model weights.

### 7. Model Evaluation
Evaluated the trained model using object detection performance metrics:

- **Precision:** Measures how many predicted damage detections are correct.
- **Recall:** Measures how many actual damage instances are successfully detected.
- **mAP50:** Evaluates detection accuracy at an IoU threshold of 0.50.
- **mAP50-95:** Evaluates detection performance across multiple IoU thresholds.

### 8. Damage Detection
- Tested the trained model on car images.
- Detected and classified different damage categories.
- Generated bounding boxes around damaged regions.
- Displayed confidence scores for each detection.

## 📊 Model Configuration

| Parameter | Configuration |
|---|---|
| Model | YOLO11s |
| Pretrained Model | YOLO11s |
| Input Image Size | 640 × 640 |
| Epochs | 50 |
| Batch Size | 16 |
| Confidence Threshold | 0.50 |
| IoU Threshold | 0.45 |
| Framework | PyTorch |
| Training Environment | Google Colab |

## 📈 Evaluation Metrics

The model performance was evaluated using:

- Precision
- Recall
- mAP50
- mAP50-95

These metrics help measure the model's ability to correctly identify and localize different types of vehicle damage.

## 🔮 Future Improvements

- Integrate the trained model with a Flask web application.
- Develop an interactive interface for uploading vehicle images.
- Integrate a RAG-based chatbot for providing additional information about car damage.
- Improve detection performance through further experimentation and dataset optimization.
- Deploy the complete application for practical use.

## 👩‍💻 Author

**Helna Shaju**

GitHub: https://github.com/helna-ks

LinkedIn: www.linkedin.com/in/helna-k-s

---

⭐ If you find this project interesting, consider giving the repository a star!
