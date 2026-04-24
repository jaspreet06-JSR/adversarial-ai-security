import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import face_recognition

from models.cnn import SimpleCNN
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Adversarial AI Dashboard", layout="wide")

st.title("🚀 Adversarial Attack Dashboard")
st.markdown("Explore CNN attacks and real-time face recognition vulnerabilities")

# -------------------- TABS --------------------
tab1, tab2 = st.tabs(["🧠 CNN Attack Demo", "🔐 Face Unlock Demo"])

# -------------------- LOAD MODEL --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/cnn.pth", map_location=device))
model.eval()

# -------------------- TAB 1: CNN --------------------
with tab1:
    st.header("CNN Adversarial Attack Demo")

    uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg"])

    epsilon = st.slider("Attack Strength (Epsilon)", 0.0, 0.3, 0.1)

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    if uploaded_file:
        image = Image.open(uploaded_file)
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Original prediction
        with torch.no_grad():
            output = model(input_tensor)

        pred = output.argmax(dim=1).item()
        prob = torch.softmax(output, dim=1).max().item()

        target = torch.tensor([pred]).to(device)

        # Attacks
        fgsm_adv = fgsm_attack(model, input_tensor, target, epsilon)
        pgd_adv = pgd_attack(model, input_tensor, target)

        with torch.no_grad():
            fgsm_out = model(fgsm_adv)
            pgd_out = model(pgd_adv)

        fgsm_pred = fgsm_out.argmax(dim=1).item()
        pgd_pred = pgd_out.argmax(dim=1).item()

        # Noise
        noise = fgsm_adv - input_tensor
        noise = noise / (noise.abs().max() + 1e-8)

        # Display
        col1, col2, col3 = st.columns(3)

        col1.image(input_tensor.squeeze().detach().cpu().numpy(),
                   caption=f"Original: {pred}", clamp=True)

        col2.image(fgsm_adv.squeeze().detach().cpu().numpy(),
                   caption=f"FGSM: {fgsm_pred}", clamp=True)

        col3.image(pgd_adv.squeeze().detach().cpu().numpy(),
                   caption=f"PGD: {pgd_pred}", clamp=True)

        st.subheader("Noise (FGSM)")
        st.image(noise.squeeze().detach().cpu().numpy(), clamp=True)

        # Confidence
        st.subheader("Confidence Comparison")

        st.write("Original")
        st.bar_chart(torch.softmax(output, dim=1).detach().cpu().numpy()[0])

        st.write("FGSM")
        st.bar_chart(torch.softmax(fgsm_out, dim=1).detach().cpu().numpy()[0])

        # Result message
        if pred != fgsm_pred:
            st.error(f"❌ Attack Successful: {pred} → {fgsm_pred}")
        else:
            st.success("✅ Model Still Correct")

# -------------------- TAB 2: FACE --------------------
with tab2:
    st.header("Real-Time Face Unlock Demo")

    if "known_encoding" not in st.session_state:
        st.session_state.known_encoding = None

    register = st.button("📸 Register Face")
    attack_mode = st.checkbox("Enable Attack")
    epsilon = st.slider("Noise Strength", 0.0, 0.5, 0.1)

    run = st.checkbox("Start Camera")
    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    def add_noise(frame, epsilon):
        noise = np.random.randn(*frame.shape) * epsilon * 255
        noisy = frame + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    while run:
        ret, frame = camera.read()
        if not ret:
             break

         # 1. Fix mirror (flip image correctly)
        frame = cv2.flip(frame, 1)

         # 2. Reduce size (THIS is the line you asked about)
        frame = cv2.resize(frame, (320, 240))

        FRAME_WINDOW.image(frame, channels="BGR")

        if not ret:
            st.error("Camera error")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if attack_mode:
             rgb_frame = add_noise(rgb_frame, epsilon)
             st.warning("⚠️ Adversarial Attack Active")

        faces = face_recognition.face_locations(rgb_frame)
        for (top, right, bottom, left) in faces:
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        encodings = face_recognition.face_encodings(rgb_frame, faces)

        label = "No Face"

        for encoding in encodings:
            if register:
                st.session_state.known_encoding = encoding
                st.success("Face Registered!")

            if st.session_state.known_encoding is not None:
                distance = np.linalg.norm(st.session_state.known_encoding - encoding)
                st.write(f"Face Distance: {distance:.2f}")

                if distance < 0.6:
                    label = "✅ Access Granted"
                else:
                    label = "❌ Access Denied"

        cv2.putText(frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if "Granted" in label else (0, 0, 255), 3)

        FRAME_WINDOW.image(frame, channels="BGR")

    camera.release()