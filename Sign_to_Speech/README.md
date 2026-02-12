# 🖐 Sign to Speech Converter

A real-time Sign Language Recognition system that converts hand gestures into text and speech using Machine Learning and MediaPipe.

---

## 🚀 Features

- Real-time hand landmark detection
- Dual-hand support
- Sign to text conversion
- Word auto-suggestions
- Text-to-Speech output
- GUI built using Tkinter
- Backspace and Clear options

---

## 🛠 Tech Stack

- Python
- OpenCV
- MediaPipe
- Scikit-learn
- Tkinter
- NumPy
- pyttsx3

---

## 📂 Project Structure

Sign-to-Speech/
│
├── Sign_to_Speech.py
├── gesture_landmark_model.pkl
├── label_map.npy
├── words_alpha.txt
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/

---

## ▶ How to Run

1. Clone the repository:

git clone https://github.com/Deba-0075/Sign-to-Speech

2. Install dependencies:

pip install -r requirements.txt

3. Run the project:

python Sign_to_Speech.py

---

## 📊 Model Details

- Model Type: Scikit-learn classifier
- Input Features: 126 hand landmark values
- Supports alphabets and SPACE token
- Trained on custom gesture dataset

---

## 📚 Dataset & Training Method

The model was trained using real-time hand gesture samples 
performed by referring to the official Indian Sign Language (ISL) 
alphabet chart published by the Indian Sign Language Research 
and Training Centre (ISLRTC), Government of India.

Hand landmarks were captured using MediaPipe through webcam input, 
and 3D landmark coordinates were used to train a Scikit-learn classifier.

This approach ensures that the dataset consists of real-time 
gesture samples rather than static downloaded images.

---

## 📷 Screenshots

Screenshot 2026-02-12 140159.png
Screenshot 2026-02-12 154948.png
Screenshot 2026-02-12 155042.png
Screenshot 2026-02-12 155442.png
Screenshot 2026-02-12 155548.png
Screenshot 2026-02-12 155148.png
Screenshot 2026-02-12 155234.png

---

## 👨‍💻 Author

Debabrata Sahu  
B.Tech CSE  
AI/ML Engineer
