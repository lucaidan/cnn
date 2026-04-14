import torch
import torchvision.transforms as transforms
from PIL import Image
from custom_cnn import CustomCNN
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CustomCNN().to(device)
model.load_state_dict(torch.load("custom_cnn.pth", map_location=device))
model.eval()

classes = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010)
    )
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return predicted.item(), confidence.item()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py path_to_image")
        sys.exit()

    image_path = sys.argv[1]

    predicted_class, confidence = predict_image(image_path)

    print(f"Predicted class: {classes[predicted_class]}")
    print(f"Confidence: {confidence:.4f}")