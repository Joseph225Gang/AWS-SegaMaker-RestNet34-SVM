import pandas as pd
import matplotlib.pyplot as plt
import os
import torch
import torchvision


import torch.nn as nn
import torch.nn.functional as F

in_size = 1

hid1_size = 8  
hid2_size = 16

out_size = 10

k_conv_size = 5

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np

torch.set_num_threads(4)

# CIFAR-10 normalization
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

# Training dataset
train_dataset = torchvision.datasets.CIFAR10(
    root='./datasets',
    train=True,
    download=True,
    transform=transform_train
)

# Testing dataset
test_dataset = torchvision.datasets.CIFAR10(
    root='./datasets',
    train=False,
    download=True,
    transform=transform_test
)


# Deterministic transform for SVM feature extraction
transform_feature = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_feature_dataset = torchvision.datasets.CIFAR10(
    root='./datasets',
    train=True,
    download=False,
    transform=transform_feature
)

# 縮減資料量（先求快跑通；若很快可再調大，例如 10000 / 2000）
train_size = 5000
test_size = 2000

rng = np.random.default_rng(42)
train_indices = rng.choice(len(train_dataset), size=train_size, replace=False)
test_indices = rng.choice(len(test_dataset), size=test_size, replace=False)

train_subset = Subset(train_dataset, train_indices)
test_subset = Subset(test_dataset, test_indices)
train_feature_subset = Subset(train_feature_dataset, train_indices)

# 注意：train_feature_subset 必須用和 train_subset 相同的 train_indices
# 這樣抽出的 512 維特徵才會跟 y_train 精準對應
train_loader = DataLoader(
    train_subset,
    batch_size=128,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_subset,
    batch_size=128,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

train_feature_loader = DataLoader(
    train_feature_subset,
    batch_size=128,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Training batches:", len(train_loader))
print("Testing batches:", len(test_loader))

print("Subset training images:", len(train_subset))
print("Subset testing images:", len(test_subset))
print("Subset training batches:", len(train_loader))
print("Subset testing batches:", len(test_loader))
# CIFAR-10 classes
classes = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)



# Basic block with two convolutional layers
class BasicBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential()

        if stride != 1 or in_channels != out_channels:

            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):

        shortcut = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += shortcut

        out = self.relu(out)

        return out

# ResNet-34 architecture
class ResNet34(nn.Module):

    def __init__(self, num_classes=10):

        super(ResNet34, self).__init__()

        self.in_channels = 64

        # MNIST: 1 channel, 28x28
        self.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Remove MaxPool for small images
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(
            BasicBlock, 64, 3, stride=1
        )

        self.layer2 = self._make_layer(
            BasicBlock, 128, 4, stride=2
        )

        self.layer3 = self._make_layer(
            BasicBlock, 256, 6, stride=2
        )

        self.layer4 = self._make_layer(
            BasicBlock, 512, 3, stride=2
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):

        layers = []

        layers.append(
            block(self.in_channels, out_channels, stride)
        )

        self.in_channels = out_channels

        for _ in range(1, num_blocks):

            layers.append(
                block(out_channels, out_channels, stride=1)
            )

        return nn.Sequential(*layers)

    # Feature extraction
    def extract_features(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        return x

    # Softmax classifier
    def forward(self, x):

        x = self.extract_features(x)

        x = self.fc(x)

        return x

    
    
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Device
device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)

# Initialize ResNet34
model = ResNet34(num_classes=10).to(device)

print("Device:", device)
print("Model device:", next(model.parameters()).device)

# Loss function and optimizer
learning_rate = 0.001

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

num_epochs = 24
loss_values = []



# Training
for epoch in range(num_epochs):

    start_time = time.time()
    epoch_loss = 0.0

    model.train()

    for images, labels in train_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)

    # Save loss for visualization
    loss_values.append(avg_loss)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.time() - start_time

    print(
        f"Epoch {epoch + 1}/{num_epochs}, "
        f"Loss: {avg_loss:.5f}, "
        f"Time: {elapsed:.2f} seconds"
    )

# Plot training loss
plt.figure(figsize=(8, 6))

plt.plot(
    range(1, num_epochs + 1),
    loss_values,
    marker='o'
)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("ResNet34 - CIFAR-10 Training Loss")
plt.grid(True)
plt.show()

# Testing
model.eval()

import numpy as np

model.eval()

X_train_features = []
y_train = []

X_test_features = []
y_test = []

with torch.no_grad():

    # Extract training features
    for images, labels in train_feature_loader:

        images = images.to(device, non_blocking=True)

        features = model.extract_features(images)

        X_train_features.append(
            features.cpu().numpy()
        )

        y_train.extend(labels.numpy())

    # Extract testing features
    for images, labels in test_loader:

        images = images.to(device, non_blocking=True)

        features = model.extract_features(images)

        X_test_features.append(
            features.cpu().numpy()
        )

        y_test.extend(labels.numpy())


# Convert to NumPy arrays
X_train_features = np.concatenate(
    X_train_features, axis=0
)

X_test_features = np.concatenate(
    X_test_features, axis=0
)

y_train = np.array(y_train)
y_test = np.array(y_test)


print("Training feature shape:", X_train_features.shape)
print("Testing feature shape:", X_test_features.shape)

from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

import time

# Create SVM classifier
svm_model = make_pipeline(
    StandardScaler(),
    LinearSVC(
             C=2,
             max_iter=10000,
             random_state=42,
             dual=False)
)

# Train SVM
start_time = time.time()

svm_model.fit(
    X_train_features,
    y_train
)

svm_training_time = time.time() - start_time

print(
    f"SVM Training Time: {svm_training_time:.2f} seconds"
)

# Prediction
start_time = time.time()

svm_predictions = svm_model.predict(
    X_test_features
)

svm_inference_time = time.time() - start_time

print(
    f"SVM Prediction Time: {svm_inference_time:.2f} seconds"
)

# Evaluation
accuracy = accuracy_score(
    y_test, svm_predictions
)

precision = precision_score(
    y_test,
    svm_predictions,
    average='weighted'
)

recall = recall_score(
    y_test,
    svm_predictions,
    average='weighted'
)

f1 = f1_score(
    y_test,
    svm_predictions,
    average='weighted'
)

print("\n===== ResNet34 + SVM Results =====")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        svm_predictions,
        target_names=classes
    )
)

import os
import joblib
import torch

os.makedirs("model_artifact", exist_ok=True)

# 1. 儲存 ResNet34 權重
torch.save(model.state_dict(), "model_artifact/resnet34_cifar10.pth")

# 2. 儲存 SVM Pipeline（包含 StandardScaler + LinearSVC）
joblib.dump(svm_model, "model_artifact/svm_pipeline.joblib")

print("Saved resnet34_cifar10.pth and svm_pipeline.joblib")

import tarfile
import sagemaker

sess = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = sess.default_bucket()
prefix = "resnet34-svm-cifar10"

tar_path = "model.tar.gz"
with tarfile.open(tar_path, "w:gz") as tar:
    tar.add("model_artifact/resnet34_cifar10.pth", arcname="resnet34_cifar10.pth")
    tar.add("model_artifact/svm_pipeline.joblib", arcname="svm_pipeline.joblib")

model_s3_uri = sess.upload_data(path=tar_path, bucket=bucket, key_prefix=f"{prefix}/model")
print("Uploaded to S3:", model_s3_uri)

import joblib
import torch

# 1. 載入存好的 SVM pipeline
svm_loaded = joblib.load("model_artifact/svm_pipeline.joblib")

# 2. 載入存好的 ResNet34 權重（沿用前面定義的 ResNet34 類別）
resnet_loaded = ResNet34(num_classes=10)
state_dict = torch.load("model_artifact/resnet34_cifar10.pth", map_location="cpu")
resnet_loaded.load_state_dict(state_dict)
resnet_loaded.eval()

# 3. 抽 5 張測試圖做推論
sample_images, sample_labels = next(iter(test_loader))
sample_5 = sample_images[:5]
labels_5 = sample_labels[:5].tolist()

with torch.no_grad():
    feats_5 = resnet_loaded.extract_features(sample_5).numpy()

preds_5 = svm_loaded.predict(feats_5).tolist()
print("True labels:     ", [classes[i] for i in labels_5])
print("Predicted labels:", [classes[i] for i in preds_5])