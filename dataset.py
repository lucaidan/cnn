import torch
import torchvision
import torchvision.transforms as transforms

def get_dataloaders(batch_size=32):

    TRANSFORMS = transforms.Compose([
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010)
        )
    ])

    train = torchvision.datasets.CIFAR10(
        root="./data-image-recognition",
        train=True,
        transform=TRANSFORMS,
        download=True
    )

    test = torchvision.datasets.CIFAR10(
        root="./data-image-recognition",
        train=False,
        transform=TRANSFORMS,
        download=True
    )

    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader