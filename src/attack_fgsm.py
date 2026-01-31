import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# -----------------------------
# 1. Device configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. Define the same CNN model
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 32, kernel_size=3)
        self.fc = nn.Linear(26 * 26 * 32, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)

# -----------------------------
# 3. Load trained model
# -----------------------------
model = CNN().to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()

# -----------------------------
# 4. Load MNIST test data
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
    shuffle=True
)

# -----------------------------
# 5. FGSM attack function
# -----------------------------
def fgsm_attack(image, epsilon, data_grad):
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    return torch.clamp(perturbed_image, 0, 1)

criterion = nn.CrossEntropyLoss()
epsilon = 0.25  # attack strength

# -----------------------------
# 6. Take one test sample
# -----------------------------
image, label = next(iter(test_loader))
image, label = image.to(device), label.to(device)

# Enable gradient tracking on input
image.requires_grad = True

# -----------------------------
# 7. Forward + backward pass
# -----------------------------
output = model(image)
loss = criterion(output, label)

model.zero_grad()
loss.backward()

# Collect gradient
data_grad = image.grad.data

# -----------------------------
# 8. Generate adversarial image
# -----------------------------
perturbed_image = fgsm_attack(image, epsilon, data_grad)

# -----------------------------
# 9. Visualization
# -----------------------------
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image.detach().cpu().squeeze(), cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("FGSM Adversarial Image")
plt.imshow(perturbed_image.detach().cpu().squeeze(), cmap="gray")
plt.axis("off")

plt.show()
