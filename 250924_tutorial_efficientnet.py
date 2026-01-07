import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용 중인 Device:", DEVICE)

# ------------------------
# 데이터 전처리
# ------------------------
transform_train = transforms.Compose([
    transforms.Resize((224,224)),  # EfficientNet 입력 크기 맞춤
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)) # ImageNet 통계
])

transform_test = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225))
])

train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
test_dataset  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ------------------------
# EfficientNet 불러오기
# ------------------------
model = models.efficientnet_b0(pretrained=True)  # 사전학습 가중치
num_features = model.classifier[1].in_features

# CIFAR-10에 맞게 classifier 수정 (10 클래스)
model.classifier[1] = nn.Linear(num_features, 10)
model = model.to(DEVICE)

# ------------------------
# Loss & Optimizer
# ------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ------------------------
# 학습 루프
# ------------------------
EPOCHS = 5
for epoch in range(EPOCHS):
    start = time.time()
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # 테스트
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {running_loss/len(train_loader):.4f}, "
          f"Test Accuracy: {acc:.2f}%, "
          f"Time: {time.time()-start:.1f} sec")

print("학습 완료")
