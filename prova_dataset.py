import numpy as np
import pandas as pd
import scipy.io
import math
import os
import ntpath
import sys
import logging
import time
import sys
import random

from torch.nn.functional import huber_loss
from CCN1D import CCN1D
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim

from importlib import reload
import plotly.graph_objects as go

from rul_handler import RulHandler
from nasa_random_data import NasaRandomizedData

train_names = [
        'Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW1',
        'Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW2',
        'Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW7',

        #'Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW3',
        'Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW4',
        'Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW5',

        #'Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW9',
        #'Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW10',
        #'Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW11',

        'RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW13',
        'RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW14',
        'RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW15',

        'RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17',
        'RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW18',
        'RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW19',

        # 'RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW21',
        # 'RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW22',
        # 'RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW23',

        'RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25',
        'RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW26',
        'RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW27',
]

test_names = [
        'Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post/data/Matlab/RW8',
        #'Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW6',
        #'Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab/RW12',
        'RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW16',
        'RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW20',
        #'RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW24',
        'RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW28',
]

nasa_data_handler = NasaRandomizedData()

rul_handler = RulHandler()

CAPACITY_THRESHOLDS = None
NOMINAL_CAPACITY = 2.2
N_CYCLE = 500
WARMUP_TRAIN = 15
WARMUP_TEST = 30

(train_x, train_y_soh, test_x, test_y_soh,
  train_battery_range, test_battery_range,
  time_train, time_test, current_train, current_test) = nasa_data_handler.get_discharge_whole_cycle_future(train_names, test_names)

train_y = rul_handler.prepare_y_future(train_names, train_battery_range, train_y_soh, current_train, time_train, CAPACITY_THRESHOLDS, capacity=NOMINAL_CAPACITY)
del globals()["current_train"]
del globals()["time_train"]
test_y = rul_handler.prepare_y_future(test_names, test_battery_range, test_y_soh, current_test, time_test, CAPACITY_THRESHOLDS, capacity=NOMINAL_CAPACITY)
del globals()["current_test"]
del globals()["time_test"]
train_x, test_x = rul_handler.compress_cycle(train_x, test_x)

x_norm = rul_handler.Normalization()
train_x, test_x = x_norm.fit_and_normalize(train_x, test_x)

train_x, train_y, train_battery_range, train_y_soh = rul_handler.delete_initial(train_x, train_y, train_battery_range, train_y_soh, WARMUP_TRAIN)
test_x, test_y, test_battery_range, test_y_soh = rul_handler.delete_initial(test_x, test_y, test_battery_range, test_y_soh, WARMUP_TEST)

train_x, train_y, train_battery_range, train_y_soh = rul_handler.limit_zeros(train_x, train_y, train_battery_range, train_y_soh)
test_x, test_y, test_battery_range, test_y_soh = rul_handler.limit_zeros(test_x, test_y, test_battery_range, test_y_soh)

train_y = train_y[:,1]
test_y = test_y[:,1]

print(train_x.shape, train_y.shape, test_x.shape, test_y.shape)

x_train_t = torch.tensor(train_x, dtype=torch.float32)
y_train_t = torch.tensor(train_y, dtype=torch.float32)
x_test_t = torch.tensor(test_x, dtype=torch.float32)
y_test_t = torch.tensor(test_y, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(x_test_t, y_test_t), batch_size=32, shuffle=False)

def train_one_epoch(model, loader, optimizer, device='cpu'):
    model.train()
    running_loss = 0.0
    
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        # Nel train_one_epoch
        predictions = model(batch_x) # (32, 1, 500)
        if predictions.dim() > 1:
            predictions = predictions.mean(dim=-1).squeeze() # Media sui 500 punti
        loss = huber_loss(predictions, batch_y, delta=1.0)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * batch_x.size(0)
        
    return running_loss / len(loader.dataset)

def validate(model, loader, device='cpu'):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            predictions = model(batch_x)
            loss = huber_loss(predictions.squeeze(), batch_y, delta=1.0)
            
            running_loss += loss.item() * batch_x.size(0)
            
            all_preds.append(predictions.squeeze().cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())
            
    # Calcolo R2 Score
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return running_loss / len(loader.dataset), r2



input_channels = 6  # Il numero di feature per ogni step temporale
hidden_channels = 64 # Valore tipico (es. 32, 64, 128)
num_layers = 3      # Numero di blocchi conv
output_size = 1     # Per la RUL solitamente vogliamo un valore singolo

# Inizializzazione
model = CCN1D(
    input_channels=input_channels, 
    hidden_channels=hidden_channels, 
    num_layers=num_layers,
    kernel_size=3,
    dropout=0.1,
    output_size=output_size
)

# Iperparametri
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

EPOCHS = 100
PATIENCE = 10
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Se non hai una classe EarlyStopping pronta, ecco una logica rapida:
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCHS):
    train_loss = train_one_epoch(model, train_loader, optimizer, device)
    val_loss, val_r2 = validate(model, test_loader, device) # Usiamo test_loader come val in questo esempio
    
    print(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Val R2: {val_r2:.4f}")
    
    # Logica Early Stopping manuale
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_state_dict(), 'best_model.pth')
        patience_counter = 0
    else:
        patience_counter += 1
        
    if patience_counter >= PATIENCE:
        print("Early stopping triggered.")
        break

