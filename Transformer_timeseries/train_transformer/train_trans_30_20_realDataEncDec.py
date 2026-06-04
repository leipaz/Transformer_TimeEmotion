# Imports and project paths
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from Transformer_timeseries.basic_functions import dataloaders, transformers

# Semilla para reproducibilidad

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup_paths
module_path = setup_paths.module_path
torch.manual_seed(0)
np.random.seed(0)

# Dataset paths
previous = 50
question = 'emotions_valence_pred'  # Columna objetivo

name_std = 'daily_train_trans_standardized'
name_imputed = name_std + '_imp_normalizedprobs_log'
save_name = name_imputed + '_missings'

path_imputed = module_path + '/data/daily_sum/' + name_imputed
path_dataset = module_path + f"/data/sequences_posteriors/posterior_log_dates_{previous}prev_{save_name}_{question}_PaddedValences.csv"

model_name = 'state_dic_model30+20_50prev_0.5drop_realDataEncDec'

# Train/val split settings
seq_len = 50
split = 0.7

# Hyperparameters
batch_size = 16
sequence_length = 50
enc_len = 30
input_dim_cont = 6  # Continuous feature count
input_dim_cat = 1   # Categorical feature count
num_categories = 2  # Category count for categorical feature
output_dim = 7      # Output dimension
d_model = 64
nhead = 8
num_layers = 3
dim_feedforward = 256
dropout = 0.5
lr = 0.001
num_epochs = 50
max_seq_len = 50

# Build train and validation loaders
groups_train, groups_val = dataloaders.Create_train_val_groups_probs_data_missingmask(path_dataset, seq_len, split)
dataset_train, dataloader_train_sub, dataset_val, dataloader_val_sub = dataloaders.create_dataloaders_probs_data_missingmaskEnc(
    groups_train, groups_val, batch_size, sequence_length, enc_len
)

# Verificar shapes de los datos
(en_cont, en_cat, dec_cont, dec_cat, 
 targets, enc_mask_cont, enc_mask_cat, 
 dec_mask_cont, dec_mask_cat, target_mask) = next(iter(dataloader_train_sub))


print("Shapes de los datos:")
print("Encoder continuous:", en_cont.shape)
print("Encoder categorical:", en_cat.shape)
print("Decoder continuous:", dec_cont.shape)
print("Decoder categorical:", dec_cat.shape)
print("Targets:", targets.shape)
print("Encoder mask continuous:", enc_mask_cont.shape)
print("Encoder mask categorical:", enc_mask_cat.shape)
print("Decoder mask continuous:", dec_mask_cont.shape)
print("Decoder mask categorical:", dec_mask_cat.shape)
print("Target mask:", target_mask.shape)

# Build model with continuous and categorical embeddings
model = transformers.TransformerModelWithMask(
    input_dim_cont=input_dim_cont,
    input_dim_cat=input_dim_cat,
    num_categories=num_categories,
    output_dim=output_dim,
    max_seq_len=max_seq_len,
    d_model=d_model,
    nhead=nhead,
    num_layers=num_layers,
    dim_feedforward=dim_feedforward,
    dropout=dropout
)

# Entrenamiento del modelo
from Transformer_timeseries.basic_functions import transformers

checkpoint_dir = module_path + '/Transformer_timeseries/models/checkpoints/'

trained_model, train_loss, val_loss = transformers.train_model_with_missingEnc(
    model=model,
    epochs=num_epochs,
    lr=lr,
    max_seq_len=max_seq_len,
    d_model=d_model,
    dataloader_train_sub=dataloader_train_sub,
    dataloader_val_sub=dataloader_val_sub,
    patience=5,
    checkpoint_dir=checkpoint_dir
)

# Save trained model weights
model_save_path = module_path + f'/Transformer_timeseries/models/{model_name}.pt'
torch.save(trained_model.state_dict(), model_save_path)
print(f'Modelo guardado en: {model_save_path}')

# Plot and save loss curves
def plot_loss(train_loss, val_loss, model_name, save_dir):
    # Create output directory if missing
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Loss plot file path
    plot_filename = os.path.join(save_dir, f'{model_name}_loss_plot.png')

    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, label='Training loss', color='blue')
    plt.plot(val_loss, label='Validation loss', color='red')
    plt.title(f'{model_name} - training and validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(plot_filename)
    print(f"Loss plot saved at: {plot_filename}")
    plt.close()

# Loss plot output directory
loss_plot_dir = module_path + '/Transformer_timeseries/train_transformer/train_results/'

plot_loss(train_loss, val_loss, model_name=model_name, save_dir=loss_plot_dir)
