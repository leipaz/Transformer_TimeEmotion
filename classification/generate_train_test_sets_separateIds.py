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
hmm_path = setup_paths.hmm_path
class_path = setup_paths.class_path
torch.manual_seed(0)
np.random.seed(0)
calculate_loss_over_all_values = False


from classification.basic_functions import dataloaders, metrics_plots,transformers
from sklearn.metrics import accuracy_score, roc_auc_score


trans_name='state_dic_model30+20_50prev_2layer_nnl_evalTrue.pt'
classifier_name=str('xgb')+'_model_31_7prev_1ahead_trans_nll_balanced.pkl'
path_dataset=(module_path+'/data/sequences_posteriors/posterior_log_dates_31prev_daily_train_class_standardized_imp_normalizedprobs_log_emotions_valence_pred.csv')


dataset=pd.read_csv(path_dataset)
print('Number of id groups: ',dataset['id_group'].nunique())

path_train_val_ids = setup_paths.project_path('data/usuarios_diasprevios/usurios_fecha_31prev_Emotions_TrainVal.csv')
train_val_ids=pd.read_csv(path_train_val_ids)

# Step 1: Filter unique IDs based on `train_val`
train_ids = train_val_ids[train_val_ids['train_val'] == 1]['id'].unique()
validation_ids = train_val_ids[train_val_ids['train_val'] == 0]['id'].unique()

train_dataset = dataset[dataset['id'].isin(train_ids)]
train_dataset.to_csv(module_path+'/data/sequences_posteriors/train_val_splits/posterior_log_31prev_train_class_trainSet.csv')
validation_dataset = dataset[dataset['id'].isin(validation_ids)]
validation_dataset.to_csv(module_path+'/data/sequences_posteriors/train_val_splits/posterior_log_31prev_train_class_validationSet.csv')

# Transformer inputs:
input_dim = 7
output_dim = 7
d_model = 64
nhead = 8
num_layers = 2

dim_feedforward = 256
dropout = 0.4
batch_size = 16
lr = 0.001
num_epochs = 10
max_seq_len = 50

# VARIABLES FOR DATALOADERS
seq_len=31
split=1 # 0.7  All data to 'train set' because classifier already trained for emotion

# define batch size and sequence length
batch_size = 16
sequence_length = 50
enc_len=30


# Load transformer model
model_state_dict = torch.load(module_path+ '/Transformer_timeseries/models/' + trans_name)
model_22_3_load= transformers.Transformer_model3(input_dim, output_dim,max_seq_len, d_model, nhead, num_layers, dim_feedforward, dropout)
model_22_3_load.load_state_dict(model_state_dict)
print('trans is loaded')


set_names=['trainSet','validationSet']

for sets in set_names:
    
    name='posterior_log_31prev_train_class_'+sets+'.csv'
    
   
    # dataloaders
    if sets=='trainSet':
        path_dataset=module_path+'/data/sequences_posteriors/train_val_splits/posterior_log_31prev_train_class_trainSet.csv'
        
    elif sets=='validationSet': 
        path_dataset=module_path+'/data/sequences_posteriors/train_val_splits/posterior_log_31prev_train_class_validationSet.csv'
        
    groups_train,groups_val=dataloaders.Create_train_val_groups(path_dataset,seq_len,split)
        
    dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub=dataloaders.create_dataloaders_TestMetrics_paddingDec(groups_train,groups_val,batch_size,sequence_length,enc_len,include_labels=True,shuffle=False)
    print('dataloaders are loaded')

    X,y= metrics_plots.get_dataset_from_transformer_selectinglastDay(dataloader_train_sub,model_22_3_load,max_seq_len,d_model,day=0) 
    X = np.reshape(X, (X.shape[0], X.shape[1] * X.shape[2])) # todo en el colnjunto de train
    #y_bin = (y > 10).astype(int)  # 1 if score > 10, else 0


    # Save the balanced train and validation sets
    np.save(module_path+'/data/train_val_sets/X_'+sets+'_stratIds.npy', X)
    np.save(module_path+'/data/train_val_sets/y_'+sets+'_stratIds.npy', y)
   
   
   
