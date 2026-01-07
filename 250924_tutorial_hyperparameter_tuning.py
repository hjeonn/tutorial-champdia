import torch 
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device : ", DEVICE)

# ------------------------
# 데이터셋 정의 (CIFAR-10)
# ------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

full_train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

print("훈련 데이터셋 이미지 개수 : ", len(full_train_dataset))
print("테스트 데이터셋 이미지 개수 : ", len(test_dataset))

# ------------------------
# CNN 모델 정의
# ------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
### Step 1. 하이퍼파라미터 후보(param_grid)를 하나씩 가져와서 교차 검증 수행
# ------------------------
## 하이퍼파라미터 후보 조합
# ------------------------
param_grid = [
    {"lr": 0.001, "batch_size": 64,  "optimizer": "adam"},
    {"lr": 0.01,  "batch_size": 64,  "optimizer": "adam"},
    {"lr": 0.001, "batch_size": 128, "optimizer": "sgd"},
]

NUM_EPOCHS = 5   # (시간 단축을 위해 5로 설정, 실제 실험 시 20 이상으로 늘려도 됨)
K = 3            # 3-Fold Cross Validation

# ------------------------
## 교차 검증
## CIFAR-10 학습 데이터를 KFold로 나눠서 train/val split
# ------------------------
kf = KFold(n_splits=K, shuffle=True, random_state=42)

for params in param_grid:
    lr = params["lr"]
    batch_size = params["batch_size"]
    opt_type = params["optimizer"]

    print(f"\n Hyperparams: {params}")
    fold_accs = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(full_train_dataset)):
        print(f"  Fold {fold+1}/{K}")

        train_subset = Subset(full_train_dataset, train_idx)
        val_subset = Subset(full_train_dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        # 모델 초기화
        model = SimpleCNN(num_classes=10).to(DEVICE)
        criterion = nn.CrossEntropyLoss()

        if opt_type == "adam":
            optimizer = optim.Adam(model.parameters(), lr=lr)
        elif opt_type == "sgd":
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

        # 학습 루프
        for epoch in range(NUM_EPOCHS):
            model.train()
            total_loss = 0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"    Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {total_loss/len(train_loader):.4f}")

        # 검증
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        fold_accs.append(acc)
        print(f"    Fold {fold+1} Validation Accuracy: {acc:.2f}%")

    mean_acc = np.mean(fold_accs)
    print(f"✅ Avg Validation Accuracy for {params}: {mean_acc:.2f}%")
