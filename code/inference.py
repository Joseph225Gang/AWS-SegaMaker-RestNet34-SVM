import json
import os
import numpy as np
import torch
import torch.nn as nn
import joblib
from PIL import Image
from io import BytesIO

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels))
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)


class ResNet34(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()
        self.layer1 = self._make_layer(64, 3, 1)
        self.layer2 = self._make_layer(128, 4, 2)
        self.layer3 = self._make_layer(256, 6, 2)
        self.layer4 = self._make_layer(512, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def extract_features(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x):
        return self.fc(self.extract_features(x))


def model_fn(model_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = ResNet34(num_classes=10)
    weights = torch.load(os.path.join(model_dir, "resnet34_cifar10.pth"),
                         map_location=device)
    net.load_state_dict(weights)
    net.to(device).eval()
    svm = joblib.load(os.path.join(model_dir, "svm_pipeline.joblib"))
    return {"resnet": net, "svm": svm, "device": device}


def input_fn(request_body, content_type):
    if content_type == "application/json":
        payload = json.loads(request_body)
        data = payload.get("instances", payload.get("image"))
        if data is None:
            raise ValueError("JSON must contain 'image' or 'instances'.")
        x = torch.tensor(data, dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected [3,32,32] or [N,3,32,32] normalized image data.")
        return x

    if content_type in ("image/jpeg", "image/png"):
        img = Image.open(BytesIO(request_body)).convert("RGB").resize((32, 32))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr).unsqueeze(0)

    raise ValueError("Use application/json, image/jpeg, or image/png.")


def predict_fn(input_data, model):
    x = input_data.to(model["device"])
    with torch.no_grad():
        features = model["resnet"].extract_features(x).cpu().numpy()
    labels = model["svm"].predict(features)
    return {"predictions": [
        {"class_id": int(i), "class_name": CLASSES[int(i)]} for i in labels
    ]}


def output_fn(prediction, accept):
    if accept not in ("application/json", "*/*"):
        raise ValueError("Only application/json output is supported.")
    return json.dumps(prediction), "application/json"
