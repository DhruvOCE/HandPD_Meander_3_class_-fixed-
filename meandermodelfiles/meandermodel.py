import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
import torchvision.models as models
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# HYPERPARAMETERS
# -----------------------------

BATCH_SIZE = 32
EPOCHS = 90
BACKBONE_LR = 5e-5
CLASSIFIER_LR = 3e-4

print("ResNet18 Optimized V6")

# -----------------------------
# DATASET
# -----------------------------

class SpiralTripleDataset(Dataset):

    def __init__(self, healthy_dir, patient_dir, early_dir, transform=None):

        self.image_paths = []
        self.labels = []
        self.transform = transform

        for fname in sorted(os.listdir(healthy_dir)):
            if fname.endswith(".jpg"):
                self.image_paths.append(os.path.join(healthy_dir, fname))
                self.labels.append(0)

        for fname in sorted(os.listdir(patient_dir)):
            if fname.endswith(".jpg"):
                self.image_paths.append(os.path.join(patient_dir, fname))
                self.labels.append(1)

        for fname in sorted(os.listdir(early_dir)):
            if fname.endswith(".jpg"):
                self.image_paths.append(os.path.join(early_dir, fname))
                self.labels.append(2)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):

        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


# -----------------------------
# DATA AUGMENTATION
# -----------------------------

curriculum = {

"train_1": transforms.Compose([
    transforms.RandomResizedCrop(256,scale=(0.95,1.0)),
    transforms.RandomRotation(3),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225])
]),

"train_2": transforms.Compose([
    transforms.RandomResizedCrop(256,scale=(0.9,1.0)),
    transforms.RandomRotation(5),
    transforms.RandomAffine(degrees=5,translate=(0.05,0.05)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225])
]),

"train_3": transforms.Compose([
    transforms.RandomResizedCrop(256,scale=(0.85,1.0)),
    transforms.RandomRotation(5),
    transforms.RandomAffine(degrees=5,translate=(0.05,0.05)),
    transforms.RandomPerspective(distortion_scale=0.15,p=0.5),
    transforms.ColorJitter(brightness=0.1,contrast=0.1),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225])
])
}

val_transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225])
])

# -----------------------------
# LOAD DATA
# -----------------------------

healthy_dir = "HealthyMeander (1)/HealthyMeander"
patient_dir = "PatientMeander"
early_dir = "EarlyParkinsons/PatientMeander"

all_data = SpiralTripleDataset(healthy_dir,patient_dir,early_dir)

all_labels = all_data.labels
all_indices = list(range(len(all_data)))

xTrain,xValid,_,_ = train_test_split(
    all_indices,
    all_labels,
    train_size=0.8,
    stratify=all_labels,
    random_state=42
)

train_data = SpiralTripleDataset(
    healthy_dir,patient_dir,early_dir,
    transform=curriculum["train_1"]
)

val_data = SpiralTripleDataset(
    healthy_dir,patient_dir,early_dir,
    transform=val_transform
)

train_dataset = Subset(train_data,xTrain)
val_dataset = Subset(val_data,xValid)

train_loader = DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
val_loader = DataLoader(val_dataset,batch_size=BATCH_SIZE,shuffle=False)

# -----------------------------
# MODEL
# -----------------------------

model = models.resnet18(weights="IMAGENET1K_V1")

for param in model.parameters():
    param.requires_grad = False

for param in model.layer1.parameters():
    param.requires_grad = True
for param in model.layer2.parameters():
    param.requires_grad = True
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features,512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),

    nn.Linear(512,256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.4),

    nn.Linear(256,3)
)

model.to(device)

# -----------------------------
# LOSS
# -----------------------------

class_weights = torch.tensor([1.0,1.5,1.4]).to(device)

loss_fn = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05
)

# -----------------------------
# OPTIMIZER
# -----------------------------

optimizer = torch.optim.AdamW([
    {"params": model.layer1.parameters(),"lr":BACKBONE_LR},
    {"params": model.layer2.parameters(),"lr":BACKBONE_LR},
    {"params": model.layer3.parameters(),"lr":BACKBONE_LR},
    {"params": model.layer4.parameters(),"lr":BACKBONE_LR},
    {"params": model.fc.parameters(),"lr":CLASSIFIER_LR}
],weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)

# -----------------------------
# TRAINING LOOP
# -----------------------------

best_val_acc = 0
patience = 15
epochs_without_improve = 0

train_acc_list = []
val_acc_list = []

for epoch in tqdm(range(EPOCHS)):

    if epoch < 20:
        train_data.transform = curriculum["train_1"]
    elif epoch < 50:
        train_data.transform = curriculum["train_2"]
    else:
        train_data.transform = curriculum["train_3"]

    model.train()

    train_correct = 0
    train_total = 0

    for X,y in train_loader:

        X,y = X.to(device),y.to(device)

        pred = model(X)
        loss = loss_fn(pred,y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = torch.argmax(pred,dim=1)

        train_correct += (preds==y).sum().item()
        train_total += y.size(0)

    train_acc = train_correct/train_total

    model.eval()

    val_preds = []
    val_targets = []

    with torch.no_grad():

        for X_val,y_val in val_loader:

            X_val,y_val = X_val.to(device),y_val.to(device)

            val_pred = model(X_val)

            val_classes = torch.argmax(val_pred,dim=1)

            val_preds.extend(val_classes.cpu().numpy())
            val_targets.extend(y_val.cpu().numpy())

    val_acc = accuracy_score(val_targets,val_preds)

    train_acc_list.append(train_acc)
    val_acc_list.append(val_acc)

    scheduler.step()

    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print(f"Train Acc: {train_acc:.4f}")
    print(f"Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:

        best_val_acc = val_acc
        epochs_without_improve = 0

        torch.save(model.state_dict(),"TransferLearning_MeanderModel_V8.pth")

    else:
        epochs_without_improve += 1

    if epochs_without_improve >= patience:
        print("Early stopping triggered")
        break

print("\nBest Validation Accuracy:",best_val_acc)

# -----------------------------
# CONFUSION MATRIX
# -----------------------------

model.load_state_dict(torch.load("TransferLearning_MeanderModel_V8.pth"))
model.eval()

val_preds = []
val_targets = []

with torch.no_grad():

    for X_val,y_val in val_loader:

        X_val,y_val = X_val.to(device),y_val.to(device)

        pred = model(X_val)

        classes = torch.argmax(pred,dim=1)

        val_preds.extend(classes.cpu().numpy())
        val_targets.extend(y_val.cpu().numpy())

cm = confusion_matrix(val_targets,val_preds)

class_names = ["Healthy","Early PD","Parkinson"]

plt.figure(figsize=(7,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="viridis",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title("Confusion Matrix — Model V8")

plt.show()

print("\nClassification Report:\n")

print(classification_report(
    val_targets,
    val_preds,
    target_names=class_names
))