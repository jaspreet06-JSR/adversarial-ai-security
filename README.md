# 🔐 Adversarial AI Security on CNN

A deep learning project demonstrating the vulnerability of Convolutional Neural Networks (CNNs) to adversarial attacks and implementing defense mechanisms, with a real-time interactive Streamlit interface.

---

## 🚀 Overview

This project explores how small, imperceptible perturbations (adversarial noise) can mislead deep learning models. It includes:

- CNN model trained on MNIST dataset
- Implementation of adversarial attacks (FGSM, PGD)
- Defense mechanism using Adversarial Training
- Real-time face recognition vulnerability demo
- Interactive UI using Streamlit

---

## 🧠 Key Features

- 🔍 CNN-based image classification
- ⚡ FGSM (Fast Gradient Sign Method) attack
- 🔁 PGD (Projected Gradient Descent) attack
- 🛡️ Adversarial training for robustness
- 🎥 Real-time webcam face recognition demo
- 📊 Visualization of model confidence and noise
- 🖥️ Interactive Streamlit dashboard

---

## 🏗️ Project Structure
## 📁 Project Structure

```
adversarial-cnn/
│
├── attacks/               # FGSM, PGD implementations
│   ├── fgsm.py
│   └── pgd.py
│
├── defenses/              # Adversarial training
│   └── adversarial_training.py
│
├── models/                # CNN architecture
│   └── cnn.py
│
├── results/               # Output images and plots
│   ├── accuracy_plot.png
│   └── visualize.py
│
├── app.py                 # Streamlit UI
├── main.py                # Testing & evaluation
├── train.py               # Model training
├── live_face_app.py       # Real-time face recognition
├── requirements.txt       # Dependencies
└── README.md
```

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/jaspreet06-JSR/adversarial-ai-security.git

# Go to project folder
cd adversarial-cnn

# Create virtual environment
python3 -m venv venv310
source venv310/bin/activate

# Install dependencies
pip install -r requirements.txt

▶️ Run the Project
python -m streamlit run app.py

Then open:
👉 http://localhost:8501

📊 Results
* Accuracy drops significantly under adversarial attacks
* FGSM: Fast but weaker attack
* PGD: Strong multi-step attack
* Adversarial training improves robustness

🧪 Demo
### 🖥️ Streamlit UI
![App UI](assets/app_ui.png)

CNN Attack Visualization
* Original vs FGSM vs PGD comparison
* Noise visualization
### ⚡ CNN Attack (FGSM / PGD)
![CNN Attack](assets/cnn_attack.png)

Face Recognition Demo
* Real-time webcam input
* Adversarial noise affects identity prediction
### 🎥 Face Recognition (Normal)

![Face Normal](assets/face_demo_normal.png)

---

### ⚠️ Face Recognition (With Attack)

![Face Attack](assets/face_demo_attack.png)

🖥️ System Details
* Framework: PyTorch
* Interface: Streamlit
* Libraries: OpenCV, NumPy, PIL

📈 Performance Metrics
* Accuracy (before attack)
* Accuracy (after attack)
* Robustness improvement after adversarial training

🔮 Future Scope
* Apply attacks on real-world datasets
* Improve defense techniques
* Deploy as web-based security testing tool
* Extend to advanced architectures (ResNet, ViT)

📚 References
1. Goodfellow et al., “Explaining and Harnessing Adversarial Examples”
2. Madry et al., “Towards Deep Learning Models Resistant to Adversarial Attacks”
3. PyTorch Documentation
4. Streamlit Documentation

👨‍💻 Author
Jaspreet Singh
M.Tech (Computer Science)