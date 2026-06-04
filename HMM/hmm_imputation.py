
import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot

#from questionaries.utils import pre_process_questionaries

import pandas as pd
import multiprocessing as mp
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from HMM.src.utils.data_utils import load_and_impute, df_to_list
from HMM.src.utils import ts_dataset
from HMM.src.utils.ts_dataset import TimeseriesDataset


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
hmm_path = setup_paths.hmm_path
torch.manual_seed(0)
np.random.seed(0)
calculate_loss_over_all_values = False


# paths
dataset_names= ['daily_train_trans_standardized','daily_train_class_standardized'] #['daily_train_trans_ratios_standardized','daily_train_class_ratios_standardized']
valence_name='emotions_valence_pred' # emotions_valence_pred valence_from_ratio

for name in dataset_names:

    path_standarized_df=module_path + '/data/daily_sum/'+name+'.csv'
    save_name_imputation=name+'_eb2_imp_probs' #'_eb2_imp_ratios_probs'
    save_name_normalized=name+'_imp_normalizedprobs_log' #_imp_ratios_normalizedprobs_log


    # IMPUTATION
    data_columns = ['steps_steps_total', 'location_distance', 'sleep_duration', 'app_usage_total', 'location_time_home', 'location_clusters_count','practiced_sport']
    valence = [ valence_name] 
    data_valence = data_columns + valence

    df_train = pd.read_csv(path_standarized_df)
    df_train.rename(columns={'user': 'id'}, inplace=True)
    
    if 'date_time' in df_train.columns:
        df_train.rename(columns={'date_time': 'date'}, inplace=True)
        
    df_train = df_train.sort_values(by=['id', 'date'], ascending=[True, True])

    # --- transform the columns of interest into list of observations
    ids=df_train['id'].values
    #anons=df_train['service_anon'].values
    dates=df_train['date'].values
    train_seq = df_to_list(df_train, data_columns)
    X_train_test= df_to_list(df_train, data_valence) # convert data and label to list to impute missing data in dataloader


    # complete sequence of data
    complete_seq=np.zeros((1,15))
    
    
    for i in range(0,len(X_train_test)):
    # defined the other necessary parameters
        seq_len = len(X_train_test[i])
        # is seq len is longer than the real length of the patient dates: padding the remaining sample sequences
        # with pad token
        pad_token = -1

        # Set rest of parameters for the data imputation
        hm_params={'hmm_path': module_path + '/HMM/models/hmm_7_states_valence_train_complete.p',
                    'pad_token': pad_token,
                    'seq_len':seq_len}

        ts_data=TimeseriesDataset(X_train_test,hparams=hm_params,add_posteriors=True,log_probs=False) # initialize Time Series to impute missing data
        
        imp_seq=ts_data.__getitem__(i) # stopped because of the runtime for all the patients

        # convert tensor into dataset with features and target

        data=imp_seq[0]
        #target=imp_seq[1]
        target=X_train_test[i][:,-1]

        data_numpy = data.numpy()
        #target_numpy = target.numpy()
        target_numpy = np.reshape(target, (-1, 1))
        month_seq= np.hstack((data_numpy,target_numpy))

        complete_seq=np.vstack((complete_seq,month_seq))

    complete_seq = complete_seq[1:, :]

    # add dates to new dataframe
    ids_imp=ids.reshape(-1,1)
    dates_imp=dates.reshape(-1,1)
    complete_seq_dates=np.hstack((ids_imp,dates_imp,complete_seq))

    # list of classifier feature names
    state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)]
    complete_cols=['id','date']+ data_columns + state_columns + [valence_name]

    imputed_seq = pd.DataFrame(complete_seq_dates, columns=complete_cols)
    imputed_seq.to_csv(module_path+"/data/daily_sum/"+save_name_imputation+'.csv', index=False)
    print('Done imputation')

    # RENORMALIZATION

    df_train = pd.read_csv(module_path + '/data/daily_sum/'+save_name_imputation+'.csv')
    state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)]
    state_probs=df_train[state_columns]

    log_probs=True
    #normalize probabilities
    prob_matrix=state_probs.values
    prob_matrix=prob_matrix+0.0001

    row_sums = prob_matrix.sum(axis=1)
    new_matrix = prob_matrix / row_sums[:, np.newaxis]

    if log_probs:
        new_matrix=np.log(new_matrix)

    # rejoin matrixes
    complete_matrix=df_train.values
    partial=complete_matrix[:,:9]
    valences=complete_matrix[:,-1].reshape(-1,1)
    new=np.hstack((partial,new_matrix,valences))

    complete_cols=['id','date']+ data_columns + state_columns + [valence_name]

    train_set = pd.DataFrame(new, columns=complete_cols)
    train_set.to_csv(module_path+"/data/daily_sum/"+ save_name_normalized+'.csv', index=False)
    print('Done normalization and saved: ',module_path+"/data/daily_sum/"+ save_name_normalized+'.csv')
