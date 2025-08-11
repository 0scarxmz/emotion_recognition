import cv2
import torch 
import torchvision.transforms as transforms
from model import EmotionCNN
from PIL import Image
import numpy as np

# load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionCNN(num_classes=7).to(device)
model.load_state_dict(torch.load('models/emotion_cnn.pth', map_location=device))
model.eval()

# Class labels
# we named it in order of the dataset pathing that ImageFolder made back in train.py line 26/27
class_labels = ['Angry', 'Disgusted', 'Fearful', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Preprocessing transform
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Initialize webcam
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    # 1) Grab a frame from the camera. If it fails, bail out.
    ret, frame = cap.read()
    if not ret:
        break

    # 2) Convert to grayscale (our model + face detector both expect 1 channel).
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 3) Find faces using Haar cascade.
    #    - scaleFactor: how much to shrink the image at each scale (1.1 is typical)
    #    - minNeighbors: how many neighbors each candidate rectangle should have to keep it
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # 4) For every detected face, crop -> preprocess → run the model -> draw result.
    for (x, y, w, h) in faces:

        # Crop the face region out of the grayscale frame
        face = gray[y:y+h, x:x+w]

        # Resize to model input size (48×48), then convert to PIL for torchvision transforms
        face_img = cv2.resize(face, (48, 48))
        face_pil = Image.fromarray(face_img)

        # Apply the same transforms as training, then add batch dim and move to device
        input_tensor = transform(face_pil).unsqueeze(0).to(device)

         # Disable gradients (we're just doing inference), get argmax class index
        with torch.no_grad():
            output = model(input_tensor) # logits: [1, num_classes]
            _, predicted = torch.max(output, 1) # predicted class id
            emotion = class_labels[predicted.item()] # map id → label (order matches ImageFolder)

        # Draw the face box + predicted emotion on the original color frame
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Show the annotated frame. Press 'q' to quit.
    cv2.imshow('Emotion Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
