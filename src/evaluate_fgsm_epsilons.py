import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# -----------------------------
# 1. Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. CNN Model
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

# -----------------------------
# 4. FGSM Attack
# -----------------------------
def fgsm_attack(image, epsilon, data_grad):
    sign_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_grad
    return torch.clamp(perturbed_image, 0, 1)

# -----------------------------
# 5. Evaluation for multiple epsilons
# -----------------------------
epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
accuracies = []

for epsilon in epsilons:
    correct = 0
    total = 0

    for image, label in test_loader:
        image, label = image.to(device), label.to(device)
        image.requires_grad = True

        output = model(image)
        init_pred = output.argmax(dim=1)

        # Skip attack if initial prediction is wrong
        if init_pred.item() != label.item():
            total += 1
            continue

        loss = criterion(output, label)
        model.zero_grad()
        loss.backward()
        data_grad = image.grad.data

        perturbed_image = fgsm_attack(image, epsilon, data_grad)
        output_adv = model(perturbed_image)
        final_pred = output_adv.argmax(dim=1)

        if final_pred.item() == label.item():
            correct += 1

        total += 1

    accuracy = correct / total * 100
    accuracies.append(accuracy)
    print(f"Epsilon: {epsilon:.2f} | Accuracy: {accuracy:.2f}%")

# -----------------------------
# 6. Plot results
# -----------------------------
plt.figure()
plt.plot(epsilons, accuracies, marker='o')
plt.xlabel("Epsilon")
plt.ylabel("Accuracy (%)")
plt.title("FGSM Attack: Accuracy vs Epsilon")
plt.grid(True)
plt.show()
