#!/usr/bin/env python

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from augmentation import AugmentedTensorDataset, get_train_transforms

class Sample:
    IMG_W = 200
    IMG_H = 66
    IMG_D = 3

# Global variables
OUT_SHAPE = 5
INPUT_SHAPE = (Sample.IMG_H, Sample.IMG_W, Sample.IMG_D)


def parse_args():
    p = argparse.ArgumentParser(description="run the trained model saved in model_weights.pt")
    p.add_argument(
        "--batch_size", type = int, default= 32, help="batch size"  
    )
    p.add_argument(
        "--epoch", type = int, default= 1, help = "number of epoch"   
    )
    p.add_argument(
        "--dropout", type = float, defalut = 0.2, help= "dropout rate" 
    )
    p.add_argument("--da", type = int, nargs = 5, default=[0, 0, 0, 0, 0],
                            help= "One-hot encoding of the applied filter in data augmenttation (da) \n"\
                            "no filter: [0,0,0,0,0]\n"\
                            "gaussian: [1,0,0,0,0]\n"\
                            "glare: [0,1,0,0,0]\n"\
                            "distortion: [0,0,1,0,0]\n"\
                            "color: [0,0,0,1,0]\n"\
                            "motion: [0,0,0,0,1]\n")
    
    return p.parse_args() 




def customized_loss(y_true, y_pred, loss="euclidean", threshold = 0.2, distribution = (0.22, 0.56, 0.22)):
    """Computes Euclidean distance or MSE + L2 output penalty across the last axis.
        y_true: ...
        y_pred: ...
        loss: ...
        threshold: value of steering to separte class 
        distribution: distribution of class (left, straight, right)
    """

    #computation of weight for each class
    dist = torch.tensor(distribution, dtype=y_pred.dtype, device=y_pred.device)
    weight_class = (1 / dist)
    weight_class = weight_class / weight_class.sum() * 3.0 #normalisation

    #choice of the loss function 
    if loss == "L2":
        l2_norm_cost = 0.001
        mse = torch.mean((y_pred - y_true) ** 2, dim=-1)
        l2_penalty = torch.sum(y_pred ** 2, dim=-1) / 2.0 * l2_norm_cost
        val = mse + l2_penalty

    elif loss == "euclidean":
        # Small epsilon (1e-8) prevents NaN gradients when y_pred == y_true
        val = torch.sqrt(torch.sum((y_pred - y_true) ** 2, dim=-1) + 1e-8)
    else:
        raise ValueError(f"Unsupported loss type: {loss}")


    steer = y_true
    w_left, w_straight, w_right = weight_class
    sample_weights = torch.full_like(val, w_straight) # create array full of  w_straight value
    sample_weights = torch.where(steer < -threshold, w_left, sample_weights) #replace the left steer with left weight
    sample_weights = torch.where(steer > threshold, w_right, sample_weights) #same with right 
    

    return torch.mean(val * sample_weights) # multiply each value with its weights


# NVIDIA's model for end-to-end driving
class PilotNet(nn.Module):
    def __init__(self, keep_prob=0.8, out_shape=OUT_SHAPE):
        super().__init__()
        dropout_rate = 1.0 - keep_prob

        # firts, 5 convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(Sample.IMG_D, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        with torch.no_grad():   
            #                         (channels, height, width) of the input of the CNN
            dummy = torch.zeros(1, Sample.IMG_D, Sample.IMG_H, Sample.IMG_W)
            flattened_size = self.conv_layers(dummy).numel()

        # then, 5 fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 1164),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(1164, 100),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(10, out_shape),
        )

    # here we fix the order of the layers
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        # Softsign activation: x / (1 + |x|)
        return F.softsign(x)

def create_model(keep_prob=0.8):
    return PilotNet(keep_prob=keep_prob, out_shape=OUT_SHAPE)

if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load training data
    x_train = np.load("data/X.npy")
    y_train = np.load("data/y.npy")

    # Convert channels-last (N, H, W, C) -> channels-first (N, C, H, W) if needed
    if x_train.ndim == 4 and x_train.shape[1:] != (Sample.IMG_D, Sample.IMG_H, Sample.IMG_W):
        if x_train.shape[1:] == (Sample.IMG_H, Sample.IMG_W, Sample.IMG_D):
            x_train = np.transpose(x_train, (0, 3, 1, 2))

    print(x_train.shape[0], "train samples")

    # Match Keras validation_split=0.1 (last 10% held out for validation)
    val_count = int(len(x_train) * 0.1)
    split_idx = len(x_train) - val_count

    x_tr, y_tr = x_train[:split_idx], y_train[:split_idx]
    x_val, y_val = x_train[split_idx:], y_train[split_idx:]

    train_transform = get_train_transforms(mode = args.da)




    epochs = 100
    batch_size = 50

    train_dataset = TensorDataset(
        torch.tensor(x_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(x_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = create_model().to(device)
    optimizer = torch.optim.Adam(model.parameters())

    best_val_loss = float("inf")
    checkpoint_path = "model_weights.pt"

    for epoch in range(1, epochs + 1):
        # Training phase (Dropout active)
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()   # reset gradient of all model params
            preds = model(batch_x)
            loss = customized_loss(batch_y, preds, loss="euclidean")    # compute loss
            loss.backward()     # compute gradient of loss
            optimizer.step()    # do gradient descent with the gradient

            train_loss += loss.item() * len(batch_x)

        train_loss /= len(train_dataset)

        # Validation phase (Dropout disabled via model.eval())
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                preds = model(batch_x)
                loss = customized_loss(batch_y, preds, loss="euclidean")
                val_loss += loss.item() * len(batch_x)

        val_loss /= len(val_dataset)

        print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            print(
                f"Epoch {epoch}: val_loss improved from {best_val_loss:.4f} to {val_loss:.4f}, "
                f"saving model to {checkpoint_path}"
            )
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)