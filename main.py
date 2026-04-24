import torch
from torchvision import datasets, transforms
from models.cnn import SimpleCNN
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/cnn.pth"))
model.eval()

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=False, transform=transforms.ToTensor()),
    batch_size=1, shuffle=True
)

epsilon = 0.2
correct = 0

for data, target in test_loader:
    data, target = data.to(device), target.to(device)
    
    # Before attack
    output = model(data)
    init_pred = output.argmax(dim=1)
    
    # Choose attack
    use_pgd = True

    if use_pgd:
        perturbed_data = pgd_attack(model, data, target)
    else:
        perturbed_data = fgsm_attack(model, data, target, epsilon)
    
    # After attack
    output = model(perturbed_data)
    final_pred = output.argmax(dim=1)
    
    if final_pred.item() == target.item():
        correct += 1

accuracy = correct / len(test_loader)
print("Accuracy after FGSM attack:", accuracy)