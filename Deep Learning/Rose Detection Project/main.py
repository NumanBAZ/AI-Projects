
from __future__ import print_function, division
import torch
from torchvision import transforms
from PIL import Image

def image_loader(loader, image_name):
    image = Image.open(image_name)
    image = loader(image).float()
    image = torch.tensor(image, requires_grad=True)
    image = image.unsqueeze(0)
    return image

data_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def get_image():
    img = 'roseImage.jpg'
    return img

def main():
    
    img = get_image()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = torch.load('rose_model_weights.pth',weights_only=False)
    model.eval()
    model.to(device)
    img = image_loader(data_transforms, img)
    img = torch.tensor(img, requires_grad = True).to(device)
    output = model(img)
    index = output.data.cpu().numpy().argmax()
    print(index)
    # 0: Toplanabilir
    # 1: Toplanamaz
    
if __name__== '__main__':
    main()