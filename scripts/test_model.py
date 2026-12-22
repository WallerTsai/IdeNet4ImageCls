import torch
from models.idenet import IdeNet

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
model = IdeNet(avgdown=True).to(device)
x = torch.randn(2, 3, 224, 224).to(device)

with torch.no_grad():
    y = model(x)

print(y.shape)