import torch
import torch.nn.functional as F

def fgsm_attack(model, data, target, epsilon):
    data.requires_grad = True
    
    output = model(data)
    loss = F.cross_entropy(output, target)
    
    model.zero_grad()
    loss.backward()
    
    data_grad = data.grad.data
    
    perturbed = data + epsilon * data_grad.sign()
    perturbed = torch.clamp(perturbed, 0, 1)
    
    return perturbed