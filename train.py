import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    f1_score
)

# ==========================================
# SETTINGS
# ==========================================
DATA_DIR = "./dataset"

BATCH_SIZE = 8
EPOCHS = 5
IMAGE_SIZE = 224

# Use all CPU threads
torch.set_num_threads(os.cpu_count())

device = torch.device("cpu")

print(f"Using device: {device}")
print(f"CPU Threads: {os.cpu_count()}")

# ==========================================
# IMAGE TRANSFORMS
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================
# LOAD DATASET
# ==========================================
full_dataset = datasets.ImageFolder(
    root=DATA_DIR
)

num_classes = len(full_dataset.classes)

print("\nDetected Classes:")
print(full_dataset.classes)

# ==========================================
# TRAIN / VALIDATION SPLIT
# ==========================================
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size]
)

# Apply transforms
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform = val_transform

# ==========================================
# DATALOADERS
# ==========================================
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# MODEL
# ==========================================
class TomatoHybridModel(nn.Module):

    def __init__(self, num_classes):

        super(TomatoHybridModel, self).__init__()

        # ConvNeXt Tiny Backbone
        self.backbone = timm.create_model(
            'convnext_tiny',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )

        self.feature_dim = 768

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        # Classification Layer
        self.classifier = nn.Linear(
            self.feature_dim,
            num_classes
        )

    def forward(self, x):

        # Extract CNN Features
        features = self.backbone(x)

        # Flatten Spatial Dimensions
        features = features.flatten(2)

        # Convert for Transformer
        features = features.permute(0, 2, 1)

        # Transformer Encoder
        transformer_out = self.transformer(features)

        # Global Average Pooling
        pooled_out = transformer_out.mean(dim=1)

        # Final Classification
        return self.classifier(pooled_out)

# ==========================================
# INITIALIZE MODEL
# ==========================================
model = TomatoHybridModel(
    num_classes=num_classes
).to(device)

# ==========================================
# LOSS FUNCTION & OPTIMIZER
# ==========================================
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4
)

# ==========================================
# TRAINING LOOP
# ==========================================
print("\nTraining Started...\n")

for epoch in range(EPOCHS):

    start_time = time.time()

    # ======================
    # TRAINING
    # ======================
    model.train()

    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total_train += labels.size(0)

        correct_train += predicted.eq(labels).sum().item()

    train_accuracy = 100 * correct_train / total_train

    # ======================
    # VALIDATION
    # ======================
    model.eval()

    val_loss = 0.0
    correct_val = 0
    total_val = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = outputs.max(1)

            total_val += labels.size(0)

            correct_val += predicted.eq(labels).sum().item()

            # Store for metrics
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    val_accuracy = 100 * correct_val / total_val

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {running_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.2f}% | "
        f"Time: {(time.time()-start_time):.1f}s"
    )

print("\nTraining Finished!")

# ==========================================
# FINAL METRICS
# ==========================================
all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)

# Confusion Matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

# Multi-class Statistics
FP = cm.sum(axis=0) - np.diag(cm)
FN = cm.sum(axis=1) - np.diag(cm)
TP = np.diag(cm)
TN = cm.sum() - (FP + FN + TP)

# Metrics
specificity = np.mean(
    TN / (TN + FP + 1e-8)
)

sensitivity = np.mean(
    TP / (TP + FN + 1e-8)
)

fpr = np.mean(
    FP / (FP + TN + 1e-8)
)

fnr = np.mean(
    FN / (FN + TP + 1e-8)
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average='weighted'
)

# ==========================================
# FINAL RESULTS
# ==========================================
print("\n========== FINAL RESULTS ==========\n")

print(f"Train Accuracy : {train_accuracy:.2f}%")
print(f"Train Loss     : {running_loss:.4f}")

print(f"Test Accuracy  : {val_accuracy:.2f}%")

print(f"Specificity    : {specificity*100:.2f}%")
print(f"Sensitivity    : {sensitivity*100:.2f}%")

print(f"FPR            : {fpr*100:.2f}%")
print(f"FNR            : {fnr*100:.2f}%")

print(f"F1-Score       : {f1*100:.2f}%")

# ==========================================
# SAVE MODEL
# ==========================================
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/tomato_disease_model.pth"
)

print("\nModel saved successfully!")