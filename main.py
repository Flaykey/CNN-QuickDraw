import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
from torch import nn
import numpy as np
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
import pandas as pd
import torchvision.transforms as T
from torch.utils.data import Dataset
import time



# Your data preparation code


class QuickDrawDataset(Dataset):
    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        x = self.X[index]
        y = self.Y[index]

        if self.transform:
            x = self.transform(x)

        return x, y



device = "cuda" if torch.cuda.is_available() else "cpu"
class CNN(nn.Module):
    
    def __init__(self,number_of_claseses,lr):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        
            nn.Flatten(),
        
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
        
            nn.Linear(128, number_of_claseses)
        )
        self.loss_fn = nn.CrossEntropyLoss()
    def forward(self,x):
        return self.model(x)

        


        
#data preparation
def main():
    start = time.time()
    augmentation = T.Compose([
    T.RandomAffine(
        degrees=15,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    )
    ])
    path = "dataset/full_numpy_bitmap_"
    categories = ["airplane","apple","bicycle","broom","banana","bed","basket","baseball","axe","angel","alarm clock","ambulance","ant","backpack","beach","belt","beard","bird","bridge","broccoli","The Eiffel Tower","The Great Wall of China","The Mona Lisa","elephant","lighthouse","cake","key","house","hourglass","kangaroo","giraffe","spider","scissors","windmill","umbrella","television","telephone","camera","bus","compass","cloud","carrot","clock","cat","crown","chair","dog"]
    print(f"Label classes: {len(categories)}")
    traindatasetX = []
    traindatasetY = []

    testdatasetX = []
    testdatasetY = []

    valdatasetX = []
    valdatasetY = []


    rng = np.random.default_rng(42)

    for i, category in enumerate(categories):
        x = np.load(path + category + ".npy")

        indices = rng.permutation(len(x))[:50000]
        x = x[indices]

        n = len(x)
        train_size = int(n * 0.70)
        val_size = int(n * 0.15)

        trainX = x[:train_size]
        valX = x[train_size:train_size + val_size]
        testX = x[train_size + val_size:]

        traindatasetX.append(trainX)
        traindatasetY.append(np.full(len(trainX), i))

        valdatasetX.append(valX)
        valdatasetY.append(np.full(len(valX), i))

        testdatasetX.append(testX)
        testdatasetY.append(np.full(len(testX), i))

    traindatasetX = np.concatenate(traindatasetX, axis=0)
    traindatasetY = np.concatenate(traindatasetY, axis=0)

    valdatasetX = np.concatenate(valdatasetX, axis=0)
    valdatasetY = np.concatenate(valdatasetY, axis=0)

    testdatasetX = np.concatenate(testdatasetX, axis=0)
    testdatasetY = np.concatenate(testdatasetY, axis=0)

    def prepare_data(X, Y):
        X = torch.from_numpy(X).reshape(-1, 1, 28, 28)
        Y = torch.tensor(Y, dtype=torch.long)
        return X, Y

    traindatasetX, traindatasetY = prepare_data(
        traindatasetX, traindatasetY
    )

    valdatasetX, valdatasetY = prepare_data(
        valdatasetX, valdatasetY
    )

    testdatasetX, testdatasetY = prepare_data(
        testdatasetX, testdatasetY
    )

    traindataset = QuickDrawDataset(
        traindatasetX,
        traindatasetY,
        transform=augmentation
    )

    valdataset = QuickDrawDataset(
        valdatasetX,
        valdatasetY
    )

    testdataset = QuickDrawDataset(
        testdatasetX,
        testdatasetY
    )

    epochs = 10
    lr = 0.001
    batch_size = 256

    model = CNN(len(categories), lr).to(device)

    weights = torch.load(
        "cnn_weights.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(weights)

    model.optimizer = optim.Adam(model.parameters(),lr=lr)

    traindatasetloader = DataLoader(
        traindataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )

    valdatasetloader = DataLoader(
        valdataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    testdatasetloader = DataLoader(
        testdataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    preparetime = time.time() - start
    print(f"Data preparation took {preparetime:.2f} seconds")

    def evaluate(model, loader, device):
        model.eval()

        correct = 0
        total = 0
        total_loss = 0

        with torch.no_grad():
            for X, Y in loader:
                X = X.to(device, non_blocking=True).float() / 255.0
                Y = Y.to(device, non_blocking=True)

                output = model(X)
                loss = model.loss_fn(output, Y)

                total_loss += loss.item() * X.size(0)

                preds = output.argmax(dim=1)
                correct += (preds == Y).sum().item()
                total += Y.size(0)

        accuracy = correct / total
        avg_loss = total_loss / total

        return accuracy, avg_loss

    best_val_acc = 0
    epochtime = 0
    trainstart = time.time()
    for epoch in range(epochs):

        model.train()
        epoch_loss = 0
        epochStart = time.time()
        for X, Y in traindatasetloader:

            X = X.to(device, non_blocking=True).float() / 255.0
            Y = Y.to(device, non_blocking=True)

            model.optimizer.zero_grad()

            output = model(X)
            loss = model.loss_fn(output, Y)

            loss.backward()
            model.optimizer.step()

            epoch_loss += loss.item() * X.size(0)

        train_loss = epoch_loss / len(traindataset)

        val_acc, val_loss = evaluate(
            model,
            valdatasetloader,
            device
        )
        if device == "cuda":
            torch.cuda.synchronize()
        epochtime = time.time() - epochStart
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc * 100:.2f}% | "
            f"Epoch took {epochtime:.2f} seconds"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_cnn_weights.pth")

    print(f"Model training took took {time.time() - trainstart:.2f} seconds")

    model.load_state_dict(
        torch.load(
        "best_cnn_weights.pth",
        map_location=device,
        weights_only=True
    )
    )

    test_acc, test_loss = evaluate(
        model,
        testdatasetloader,
        device
    )

    print(f"Test Accuracy: {test_acc * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    torch.save(model.state_dict(),"cnn_weights.pth")
    model.to("cpu")

    # window = draw.DrawScreen(700,700,28)
    # window.run(model=model,categories=categories)

if __name__ == "__main__":
    main()