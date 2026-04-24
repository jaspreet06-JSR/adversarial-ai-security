import torch
import torch.nn.functional as F
from attacks.fgsm import fgsm_attack

def train_with_defense(model, train_loader, optimizer, device, epsilon=0.2):
    model.train()
    
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        
        adv_data = fgsm_attack(model, data, target, epsilon)
        
        optimizer.zero_grad()
        output = model(adv_data)
        
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()