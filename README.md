# AuthentiFace
🧠 Human Authenticity Verification using Machine Learning
Overview

With the rise of deepfakes, AI-generated faces, and spoofing attacks, it has become difficult to verify whether a human appearing in a video or image is real or artificially generated.
This project focuses on building a human authenticity verification pipeline using machine learning and computer vision, starting from face detection and preprocessing and extending toward deepfake/spoof detection.

The project is designed to be learned and implemented from scratch, emphasizing understanding over black-box usage.

🎯 Problem Statement

Existing systems can be easily fooled by:

AI-generated faces

Deepfake videos

Low-resolution or manipulated visuals

While deepfake detection models exist in research, many are not optimized for real-world constraints such as:

Low resolution

Occluded faces

Background noise

Partial facial visibility

👉 There is a need for a robust human authenticity verification system that works under real-world conditions.

**Proposed System**

The proposed system aims to verify human authenticity by analyzing visual data and identifying whether the person appearing in a video or image is real or artificially generated. Instead of relying on a single model, the solution is designed as a modular machine learning pipeline that progressively refines input data before making a decision.

1️⃣ Input Acquisition

The system accepts video input (recorded or live). Video-based input is chosen because it provides richer temporal and spatial information compared to single images, which is crucial for detecting subtle inconsistencies present in fake or manipulated content.

2️⃣ Frame Extraction

The video is decomposed into individual frames at a controlled interval. This ensures:

Redundant frames are avoided

Computational cost is reduced

Only informative visual samples are processed

Each extracted frame represents a snapshot of facial appearance under different expressions, angles, and lighting conditions.

3️⃣ Face Detection

Faces are detected from each frame using a Haar Cascade-based face detector. This step isolates the Region of Interest (ROI) by removing unnecessary background information, allowing the system to focus purely on facial features.

To improve reliability:

Faces below a minimum size threshold are ignored

Bounding boxes are adjusted to reduce partial detections

This filtering significantly reduces false positives such as background objects or facial fragments.

4️⃣ Face Preprocessing

Detected faces are standardized through preprocessing to make them suitable for machine learning models:

Cropping only the facial region

Resizing all faces to a fixed dimension

Normalizing pixel values

This ensures consistency across the dataset and improves model generalization.

5️⃣ Dataset Formation

Processed face images are stored in NumPy (.npy) format, enabling:

Fast loading during training

Efficient memory usage

Easy integration with ML/DL frameworks

At this stage, the system produces a clean and structured facial dataset representing real-world conditions.

6️⃣ Feature Learning & Classification (Planned)

A deep learning model (CNN-based) will be trained on the prepared dataset to learn:

Texture inconsistencies

Facial symmetry irregularities

Artifacts commonly present in fake or AI-generated faces

The model will classify inputs into:

Authentic Human

Non-Authentic / Manipulated

7️⃣ Decision & Output

Based on model confidence, the system outputs a final authenticity decision. The modular design allows the solution to be extended for:

Real-time verification

Interview proctoring systems

Secure identity validation

🔑 Key Strengths of the Proposed Solution

Works under real-world constraints (low resolution, partial faces)

Modular and scalable architecture

Focuses on practical deployment, not just theoretical accuracy

Designed for continuous improvement with better detectors and models
Machine Learning (CNN – future stage)

GitHub for version control
