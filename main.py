import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from custom_cnn import CustomCNN
from dataset import get_dataloaders
from train import train_model


def plot_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    ax1.plot(history['train_loss'], label='Train Loss', marker='o')
    ax1.plot(history['val_loss'], label='Val Loss', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracy
    ax2.plot(history['train_accuracy'], label='Train Accuracy', marker='o')
    ax2.plot(history['val_accuracy'], label='Val Accuracy', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300)
    print("\nTraining history saved to 'training_history.png'")
    plt.show()


def main():
    print("="*60)
    print("Starting CIFAR-10 Training")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    train_loader, val_loader = get_dataloaders(batch_size=32)
    criterion = nn.CrossEntropyLoss()
    dataloaders = {
        'train': train_loader,
        'val': val_loader
    }
    model = CustomCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("Training model...\n")
    model, history = train_model(model, dataloaders, criterion, optimizer, num_epochs=3, device=device)
    
    print("\nSaving model...")
    torch.save(model.state_dict(), "custom_cnn.pth")
    print("Model saved to 'custom_cnn.pth'\n")
    
    # Plot training history
    plot_history(history)
    
    print("="*60)
    print("Training Complete!")
    print(f"Best Val Accuracy: {max(history['val_accuracy'])*100:.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()