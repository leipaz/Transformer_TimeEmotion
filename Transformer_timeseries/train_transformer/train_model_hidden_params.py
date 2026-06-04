
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup_paths
module_path = setup_paths.module_path


# Imports
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
# Project path setup
from Transformer_timeseries.basic_functions import dataloaders, transformers
import matplotlib.pyplot as plt


# Initial configuration
torch.manual_seed(0)
np.random.seed(0)

# Run settingsuration variables
previous = 50
question = 'emotions_valence_pred'
name_std = 'daily_train_trans_standardized'
name_imputed = name_std + '_imp_normalizedprobs_log'
save_name = name_imputed + '_missings'

path_imputed = module_path + '/data/daily_sum/' + name_imputed
path_dataset = module_path + "/data/sequences_posteriors/posterior_log_dates_" + str(previous) + \
               "prev_" + str(save_name) + '_' + str(question) + "_PaddedValences.csv"

seq_len = 50
split = 0.7
batch_size = 16
sequence_length = 50
enc_len = 30

# Cargar datos
groups_train, groups_val = dataloaders.Create_train_val_groups_probs_data_missingmask(path_dataset, seq_len, split)
dataset_train, dataloader_train_sub, dataset_val, dataloader_val_sub = dataloaders.create_dataloaders_probs_data_missingmask(groups_train, groups_val, batch_size, sequence_length, enc_len, data_dec='hidden_states')


# Verificar las formas de los datos
encoder_data, decoder_data, target_data, decoder_mask, target_mask = next(iter(dataloader_train_sub))
print("Data shapes:")
print(f"Encoder: {encoder_data.shape}, Decoder: {decoder_data.shape}, Target: {target_data.shape}")

# Hyperparameter grid
param_grid = {
    "d_model": [32, 64],
    "nhead": [4, 8, 16],
    "num_layers": [3, 4, 6],
    "dim_feedforward": [128, 256, 512],
    "dropout": [0.3, 0.5],
    "lr": [0.01, 0.001],
}

# Training settings
num_epochs = 50
max_seq_len = 50
lowest_mse = float('inf')
best_model = None
best_params = None

# Inicializar archivo de resultados
results_file = module_path + "/Transformer_timeseries/train_transformer/hyperparameter_results_hidden_lessskoll.csv"
if not os.path.exists(results_file):
    with open(results_file, 'w') as f:
        f.write("d_model,nhead,num_layers,dim_feedforward,dropout,lr,mse,std_mse,mae,std_mae\n")

# Cross-validation loop
for params in ParameterGrid(param_grid):
    print(f"Testing parameters: {params}")

    # Instantiate model with current hyperparameters
    model = transformers.Transformer_model3(
        input_dim=7,
        output_dim=7,
        max_seq_len=max_seq_len,
        d_model=params['d_model'],
        nhead=params['nhead'],
        num_layers=params['num_layers'],
        dim_feedforward=params['dim_feedforward'],
        dropout=params['dropout'],
        logprob=True,
        prob=False
    )

    # Entrenar modelo
    model, train_loss, val_loss = transformers.train_model_HiddenStates(
        model,
        epochs=num_epochs,
        lr=params['lr'],
        max_seq_len=max_seq_len,
        d_model=params['d_model'],
        dataloader_train_sub=dataloader_train_sub,
        dataloader_val_sub=dataloader_val_sub,
        eval=False,
        patience=5,
        checkpoint_dir=None
    )

    # Evaluar modelo
    val_predictions, val_targets = transformers.evaluate_model(
        model, dataloader_val_sub, max_seq_len, params['d_model'], apply_mask=False)

    # Compute metrics
    mse = np.mean((val_predictions - val_targets)**2)
    mae = np.mean(np.abs(val_predictions - val_targets))
    std_mse = np.std((val_predictions - val_targets)**2)
    std_mae = np.std(np.abs(val_predictions - val_targets))

    # Save posterior sequencess en el archivo
    with open(results_file, 'a') as f:
        f.write(f"{params['d_model']},{params['nhead']},{params['num_layers']},{params['dim_feedforward']},"
                f"{params['dropout']},{params['lr']},{mse},{std_mse},{mae},{std_mae}\n")

    print(f"mse: {mse}, std_mse: {std_mse}, mae: {mae}, std_mae: {std_mae}")

    # Actualizar mejor modelo si corresponde
    if mse < lowest_mse:
        best_model = model
        best_params = params
        lowest_mse = mse

# Save best model
best_model_name = f"state_dic_model30+20_50prev_{best_params['dropout']}drop_HiddenStates_" \
                  f"dmodel{best_params['d_model']}_nhead{best_params['nhead']}_numlayers{best_params['num_layers']}.pt"
best_model_path = os.path.join(module_path, 'Transformer_timeseries/models', best_model_name)
torch.save(best_model.state_dict(), best_model_path)
print(f"Best model saved as: {best_model_name}")

# Plot training/validation loss
def plot_loss(train_loss, val_loss, model_name, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    plot_filename = os.path.join(save_dir, f'{model_name}_loss_plot.png')
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, label='Training Loss', color='blue')
    plt.plot(val_loss, label='Validation Loss', color='red')
    plt.title(f'{model_name} - Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(plot_filename)
    print(f"Loss plot saved at {plot_filename}")
    plt.close()

# Plot loss curves for best model
loss_plot_dir = module_path + '/Transformer_timeseries/train_transformer/train_results/hidden_s/'
plot_loss(train_loss, val_loss, model_name=best_model_name, save_dir=loss_plot_dir)

# Mostrar las 5 mejores configuraciones
print("Top 5 configurations:")
results_df = pd.read_csv(results_file)
print(results_df.sort_values(by="mse").head(5))
