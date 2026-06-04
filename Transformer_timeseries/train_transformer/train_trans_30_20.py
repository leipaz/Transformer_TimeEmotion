import os
import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot
from Transformer_timeseries.basic_functions import dataloaders, metrics_plots,transformers
import matplotlib.pyplot as plt

import pandas as pd
import multiprocessing as mp


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import setup_paths
module_path = setup_paths.module_path
torch.manual_seed(0)
np.random.seed(0)


previous=50
question='emotions_valence_pred' # target column 

name_std='daily_train_trans_standardized'
name_imputed=name_std+'_imp_normalizedprobs_log'
save_name=name_imputed + '_missings' 

path_imputed =module_path + '/data/daily_sum/'+name_imputed


path_dataset=module_path+"/data/sequences_posteriors/posterior_log_dates_"+str(previous)+"prev_"+str(save_name)+'_'+str(question)+"_PaddedValences.csv"
model_name='state_dic_model30+20_50prev_TopParams_HiddenStates'


# variable for group spliting 
seq_len=50
split=0.7

# define batch size and sequence length
batch_size = 16
sequence_length = 50
enc_len=30


groups_train,groups_val=dataloaders.Create_train_val_groups_probs_data_missingmask(path_dataset,seq_len,split)
dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub=dataloaders.create_dataloaders_probs_data_missingmask(groups_train,groups_val,batch_size,sequence_length,enc_len,data_dec='hidden_states')

encoder_data, decoder_data, target_data, decoder_mask, target_mask= next(iter(dataloader_train_sub))

print(encoder_data.shape)
print(decoder_data.shape)
print(target_data.shape)
print(decoder_mask.shape)
print(target_mask.shape)

# Define hyperparameters
input_dim = 7
output_dim = 7
d_model = 32 #64
nhead = 4 #8
num_layers = 3
dim_feedforward = 128 # 256
dropout =0.3 #0.5
batch_size = 16
lr = 0.001
num_epochs = 50
max_seq_len = 50


# Create model, loss function, and optimizer

model_25_eval = transformers.Transformer_model3(input_dim, output_dim,max_seq_len, d_model, nhead, num_layers, dim_feedforward, dropout,logprob=True,prob=False)
model_25_eval, train_loss, epoch_val_loss=transformers.train_model_HiddenStates(model_25_eval, num_epochs, lr, max_seq_len, d_model, dataloader_train_sub, dataloader_val_sub, eval=False, patience=5, checkpoint_dir=module_path+ '/Transformer_timeseries/models/checkpoints/')
_to_save = model_25_eval.module if isinstance(model_25_eval, nn.DataParallel) else model_25_eval
torch.save(_to_save.state_dict(),module_path+ '/Transformer_timeseries/models/'+model_name+'.pt')
print('model_saved')


# Plotting and saving the loss
def plot_loss(train_loss, val_loss, model_name, save_dir):
    # Create the directory if it does not exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Define the path where the plot will be saved
    plot_filename = os.path.join(save_dir, f'{model_name}_loss_plot.png')

    plt.figure(figsize=(10, 6))

    # Plot training and validation loss
    plt.plot(train_loss, label='Training Loss', color='blue')
    plt.plot(val_loss, label='Validation Loss', color='red')

    # Add labels and title
    plt.title(f'{model_name} - Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Save the plot as an image
    plt.savefig(plot_filename)
    print(f"Loss plot saved at {plot_filename}")
    
    # Close the plot to free up memory
    plt.close()

# Define the directory where the loss plot will be saved
loss_plot_dir = module_path + '/Transformer_timeseries/train_transformer/train_results/'

# Call the plot_loss function, passing the model name and directory
plot_loss(train_loss, epoch_val_loss, model_name=model_name, save_dir=loss_plot_dir)
