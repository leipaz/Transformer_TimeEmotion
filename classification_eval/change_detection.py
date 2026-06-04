from scipy.stats import entropy


import torch
import torch.nn as nn
import numpy as np
import time
import math
import joblib
from matplotlib import pyplot
from Transformer_timeseries.basic_functions import dataloaders, metrics_plots,transformers,classification_func
from Exploration_perpatient.utils import data_analysis

import pandas as pd
import multiprocessing as mp


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
hmm_path = setup_paths.hmm_path
torch.manual_seed(0)
np.random.seed(0)
calculate_loss_over_all_values = False

path_dataset=module_path+"/data/sequences_posteriors/posterior_bygroups_class_log_normalized_31prev.csv"
df=pd.read_csv(path_dataset)
what_ids='no_mental'

if what_ids=='all':
    ids=df['id'].unique()
    
elif what_ids=='mental':
    with open(module_path+'/data/ids_cohorts/ids_mental.txt', 'r') as file:
        ids = [int(line.strip()) for line in file]
    
elif what_ids=='no_mental':
    with open(module_path+'/data/ids_cohorts/ids_nomental.txt', 'r') as file:
        #ids_nomental//other
        ids = [int(line.strip()) for line in file]
        
    
print('N ids: ',len(ids))

classifier_name='xgb_model_31_7prev_1ahead_trans_nll_balanced.pkl'
model_path = module_path +'/Transformer_timeseries/models/'+classifier_name
mlp_clf = joblib.load(model_path)

complete_data_div= []  
complete_data_ent= []
window_size=3

def calculate_js_distance(p, q):
    m = 0.5 * (p + q)
    js_distance = 0.5 * (entropy(p, m) + entropy(q, m))
    return js_distance


def calculate_entropy(prob_dist):
    return entropy(prob_dist, base=3)

# Function to calculate average entropy over a temporal window of 3 previous days
def calculate_average_entropy(data, window_size=2):
    num_days, num_columns = data.shape
    num_days=num_days-1
    avg_entropy = np.zeros(num_days)

    for i in range(num_days):
        start_idx = max(0, i - window_size+1 )
        end_idx = i +1

        window_data = data[start_idx:end_idx, :]
        row_entropies = np.apply_along_axis(calculate_entropy, axis=1, arr=window_data)
    

        avg_entropy[i] = np.mean(row_entropies)

    return avg_entropy


for id in ids:
    print('id: ',id)
    data=df[df['id']==id]
    seq_len=31
    split=1

    # define batch size and sequence length
    batch_size = 1
    sequence_length = 50
    enc_len=30

    groups_train,groups_val=dataloaders.Create_train_val_groups_Database(data,seq_len,split)
    dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub=dataloaders.create_dataloaders_TestMetrics_paddingDec(groups_train,groups_val,batch_size,sequence_length,enc_len,include_labels=True,shuffle=False)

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

    # Load the saved model
    model_state_dict = torch.load(module_path+ '/Transformer_timeseries/models/state_dic_model30+20_50prev_2layer_nnl_evalTrue.pt')

    trans_model= transformers.Transformer_model3(input_dim, output_dim,max_seq_len, d_model, nhead, num_layers, dim_feedforward, dropout)
    trans_model.load_state_dict(model_state_dict)


    X_train,y_train= metrics_plots.get_dataset_from_transformer_selectinglastDay(dataloader_train_sub,trans_model,max_seq_len,d_model,day=0) 
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1] * X_train.shape[2]))

    n_days_class=7
    variables=n_days_class*7
    X_train=X_train[:,-variables:]
    y_train_diff = np.abs(np.diff(y_train))
    y_train_diff = np.where(np.logical_or(y_train_diff == 1, y_train_diff == 2), 1, y_train_diff)
    y_train_diff = y_train_diff.reshape(-1, 1)
    

    
    probabilities_series=mlp_clf.predict_proba(X_train)

    # divergence
    js_distances = [calculate_js_distance(probabilities_series[max(0, i - window_size):i, :].mean(axis=0),
                                        probabilities_series[i, :]) for i in range(1, len(probabilities_series))]
    js_distances = np.array(js_distances)
    js_distances = js_distances.reshape(-1, 1)
    
    #entropy
    average_entropy = calculate_average_entropy(probabilities_series,window_size)
    average_entropy = np.array(average_entropy)
    average_entropy = average_entropy.reshape(-1, 1)
    
    
    complete_id_div = np.hstack((js_distances,y_train_diff))
    complete_id_ent = np.hstack((average_entropy,y_train_diff))
    
    if len(complete_data_div) == 0:
        print("The array is empty")
        complete_data_div=complete_id_div
        complete_data_ent=complete_id_ent
        
    else:
        complete_data_div=np.vstack((complete_data_div,complete_id_div))
        complete_data_ent=np.vstack((complete_data_ent,complete_id_ent))


np.save(module_path +'/Transformer_timeseries/data/JSDivergence_Healthy_xgb.npy', complete_data_div)
np.save(module_path +'/Transformer_timeseries/data/Entropy_Healthy_xgb.npy', complete_data_ent)

print('Arrays saved')
