import torch
import torch.nn as nn
from torchvision import datasets, transforms

# -----------------------------
# 1. Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. CNN Model (same as training)
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, 3)
        self.fc = nn.Linear(26 * 26 * 32, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = CNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()

# -----------------------------
# 3. Dataset
# -----------------------------
transform = transforms.ToTensor()

test_dataset = datasets.MNIST(
    root="../data",
    train=False,
    download=True,
    transform=transform
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False
)

criterion = nn.CrossEntropyLoss()
epsilon = 0.25

# -----------------------------
# 4. FGSM attack
# -----------------------------
def fgsm_attack(image, epsilon, data_grad):
    sign_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_grad
    return torch.clamp(perturbed_image, 0, 1)

# -----------------------------
# 5. Evaluation
# -----------------------------
correct_clean = 0
correct_adv = 0
total = 0

for image, label in test_loader:
    image, label = image.to(device), label.to(device)
    image.requires_grad = True

    # Clean prediction
    output = model(image)
    init_pred = output.argmax(dim=1)
    if init_pred.item() == label.item():
        correct_clean += 1

    # Backward for FGSM
    loss = criterion(output, label)
    model.zero_grad()
    loss.backward()
    data_grad = image.grad.data

    # Adversarial image
    perturbed_image = fgsm_attack(image, epsilon, data_grad)

    # Adversarial prediction
    output_adv = model(perturbed_image)
    final_pred = output_adv.argmax(dim=1)
    if final_pred.item() == label.item():
        correct_adv += 1

    total += 1

# -----------------------------
# 6. Results
# -----------------------------
clean_acc = correct_clean / total * 100
adv_acc = correct_adv / total * 100

print(f"Clean Accuracy: {clean_acc:.2f}%")
print(f"FGSM Accuracy (epsilon={epsilon}): {adv_acc:.2f}%")
print(f"Accuracy Drop: {clean_acc - adv_acc:.2f}%")
