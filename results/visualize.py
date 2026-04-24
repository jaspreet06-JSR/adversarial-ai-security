import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from models.cnn import SimpleCNN
from attacks.fgsm import fgsm_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/cnn.pth"))
model.eval()

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=False, transform=transforms.ToTensor()),
    batch_size=1, shuffle=True
)

epsilons = [0, 0.05, 0.1, 0.2, 0.3]
accuracies = []

examples = []

for epsilon in epsilons:
    correct = 0
    adv_examples = []
    
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        
        perturbed_data = fgsm_attack(model, data, target, epsilon)
        
        output = model(perturbed_data)
        pred = output.argmax(dim=1)
        
        if pred.item() == target.item():
            correct += 1
        
        if len(adv_examples) < 5:
            adv_examples.append((data.squeeze().cpu(), perturbed_data.squeeze().cpu()))
    
    accuracy = correct / len(test_loader)
    accuracies.append(accuracy)
    examples.append(adv_examples)

# Plot accuracy graph
plt.plot(epsilons, accuracies, marker='o')
plt.title("Accuracy vs Epsilon (FGSM)")
plt.xlabel("Epsilon")
plt.ylabel("Accuracy")
plt.grid()
plt.savefig("results/accuracy_plot.png")
plt.show()

# Show images
for i in range(len(epsilons)):
    fig, axes = plt.subplots(1, 5, figsize=(10,2))
    fig.suptitle(f"Epsilon = {epsilons[i]}")
    
    for j in range(5):
        axes[j].imshow(examples[i][j][1], cmap="gray")
        axes[j].axis('off')
    
    plt.show()