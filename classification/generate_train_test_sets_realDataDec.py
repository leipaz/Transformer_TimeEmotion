import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot

import joblib
import pandas as pd
import multiprocessing as mp

from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
from sklearn.metrics import f1_score


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
torch.manual_seed(0)
np.random.seed(0)
calculate_loss_over_all_values = False

from classification.basic_functions import dataloaders, metrics_plots,transformers
from sklearn.metrics import accuracy_score, roc_auc_score


trans_name='state_dic_model30+20_50prev_TopParams_realDataDec.pt'
classifier_name=str('xgb')+'_model_31_7prev_1ahead_TopTrans_realDataDec.pkl'
path_dataset=(module_path+'/data/sequences_posteriors/posterior_log_dates_31prev_daily_train_class_standardized_imp_normalizedprobs_log_missings_emotions_valence_pred.csv')
dataset=pd.read_csv(path_dataset)
print('Number of id groups: ',dataset['id_group'].nunique())


# Define hyperparameters
input_dim = 7
output_dim = 7
d_model = 32 #64
nhead = 16 #8
num_layers = 6 #3
dim_feedforward = 256
dropout = 0.3 #0.5
batch_size = 1
lr = 0.001
num_epochs = 50
max_seq_len = 50


# VARIABLES FOR DATALOADERS
seq_len=31
split=1 # 0.7  All data to 'train set' because classifier already trained for emotion

# define batch size and sequence length
batch_size = 1
sequence_length = 50
enc_len=30


# Load transformer model
model_state_dict = torch.load(module_path+ '/Transformer_timeseries/models/' + trans_name)
model_22_3_load = transformers.Transformer_model3(input_dim, output_dim,max_seq_len, d_model, nhead, num_layers, dim_feedforward, dropout,logprob=False,prob=False)
model_22_3_load.load_state_dict(model_state_dict)
print('trans is loaded')


groups_train, groups_val = dataloaders.Create_train_val_groups_probs_data_missingmask(path_dataset, seq_len, split,target='valence')
dataset_train, dataloader_train_sub=dataloaders.create_dataloaders_TestMetrics_paddingDec_realDataDec(groups_train, groups_val, batch_size, sequence_length, enc_len, include_labels=True, shuffle=True, first_uniform=False,add_realData_enc=True)

print('dataloaders are loaded')

X,y= metrics_plots.get_dataset_from_transformer_selectinglastDay_realData(dataloader_train_sub,model_22_3_load,max_seq_len,d_model,day=0) 
X = np.reshape(X, (X.shape[0], X.shape[1] * X.shape[2])) # todo en el colnjunto de train
#y_bin = (y > 10).astype(int)  # 1 if score > 10, else 0


from sklearn.model_selection import StratifiedShuffleSplit

# Assuming X and y_bin are already defined as per your provided code
# StratifiedShuffleSplit object for balanced splitting
split_ratio = 0.8  # 70% training, 30% validation
sss = StratifiedShuffleSplit(n_splits=1, test_size=(1 - split_ratio), random_state=0)

# Generate the train/val indices
for train_index, val_index in sss.split(X, y):
    X_train_balanced, X_val_balanced = X[train_index], X[val_index]
    y_train_balanced, y_val_balanced = y[train_index], y[val_index]

# Save the balanced train and validation sets
np.save(module_path+'/data/train_val_sets/X_train0.8_valence_TopTrans_realDataDec.npy', X_train_balanced)
np.save(module_path+'/data/train_val_sets/y_train0.8_valence_TopTrans_realDataDec.npy', y_train_balanced)
np.save(module_path+'/data/train_val_sets/X_val0.8_valence_TopTrans_realDataDec.npy', X_val_balanced)
np.save(module_path+'/data/train_val_sets/y_val0.8_valence_TopTrans_realDataDec.npy', y_val_balanced)
