import os
import torch
import torch.nn as nn
import torch.optim as optim
from model import EmotionCNN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# Paths
# download the FER2013 dataset from https://www.kaggle.com/datasets/msambare/fer2013
train_dir = 'data/archive/train'
test_dir = 'data/archive/test'

# Image transformations. Rexize to 48x48, convert to grayscale, normalize with mean and std of 0.5. 
# Basically to to turn the tensor of the image from 0-255 to -1 to 1.
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Load datasets
# here is we assign numeric labels based on the folder names using ImageFolder
train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

# data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Confirm class labels
print("Training classes:", train_dataset.classes)
print("Number of training samples:", len(train_dataset))
print("Number of test samples:", len(test_dataset))

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Model, Loss, Optimizer
model = EmotionCNN(num_classes=len(train_dataset.classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
num_epochs = 30

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()


        
        running_loss += loss.item()

        # Calculate accuracy
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    acc = 100. * correct / total
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {acc:.2f}%')

# Save the model
torch.save(model.state_dict(), 'models/emotion_cnn.pth')
print("Model saved to 'models/emotion_cnn.pth'")