import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot


import pandas as pd
import multiprocessing as mp
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from HMM.src.utils.data_utils import df_to_list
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


def generate_group_sequences(X_train_test, previous, posterior, state_columns, id_index, posteriors_indexes, target_index,padding_vector = np.zeros((7,)), add_cohort=False, add_ValenceDistr=False):

    if add_ValenceDistr:
        n_states = 10
    else:
        n_states = 7

    not_complete = 0

    # posteriors_sequences_valence=np.zeros((1,(n_states*previous)+2))
    if add_cohort:
        patient_states_seq = np.zeros((1, n_states + 5))  # 5: date, id, cohort, group_id,valence
        anon_id = pat_df[:, 2]
    else:
        patient_states_seq = np.zeros((1, n_states + 4))  # 5: date, id, group_id,valence

    tot_ind_perquestion = 0


    for patient in range(0, len(X_train_test)):
        print('patient', patient)

        pat_df = X_train_test[patient]

        if add_ValenceDistr:
            X_posteriors = pat_df[:, posteriors_indexes:posteriors_indexes + 10]
        else:
            X_posteriors = pat_df[:, posteriors_indexes:posteriors_indexes + 7]

        indices = np.argwhere(~np.isnan(pat_df[:, target_index].astype(float)))
        train_id = pat_df[:, id_index]
        valence_id = pat_df[:, target_index]

        previous_id = 0.1  # non existing id 
        group = 0
        len_ind = len(indices)
        tot_ind_perquestion += len_ind

        for i in indices:
            index = i[0]
            #print('Hay disponibles: ', index, 'prev: ', previous)

            # Enough prior days available
            if index + 1 >= previous:
                #print('entra: ', index, 'prev: ', previous)
                index_previous_df = X_posteriors[index - previous + 1:index + posterior + 1, :]
                previous_seq = index_previous_df.reshape(previous + posterior, n_states)

            # Not enough prior days; pad sequence
            else:
                #print(f"No hay suficientes días previos, usando {index + 1} días disponibles y rellenando {previous - (index + 1)} días con padding.")
                available_days = X_posteriors[0:index + 1, :]  # Use available prior days
                padding_needed = previous - (index + 1)  # Days needed to reach window length

                # Build padding rows
                padding = np.tile(padding_vector, (padding_needed, 1))  # Crear las filas de padding

                # Concatenate padding with available days
                previous_seq = np.vstack((padding, available_days)).reshape(previous + posterior, n_states)

            one_seq_posteriors = np.vstack(previous_seq)  # concatenar secuencias

            id_seq = np.ones((previous + posterior, 1)) * train_id[index]

            # Definir el group id para distinguir cada serie temporal
            if previous_id == train_id[index]:
                group += 1
            else:
                group = 0

            group_stamp = '_0' + str(group)
            id = str(train_id[index])
            previous_id = train_id[index]
            group_id = id + group_stamp

            group_seq = np.array([group_id] * (previous + posterior)).reshape(-1, 1)  # group id para distinguir series del mismo id
            valence_seq = np.ones((previous + posterior, 1)) * valence_id[index]

            date_seq = []
            date_array = np.arange(1, previous + posterior + 1)
            for el in date_array:
                date_seq.append([el])

            if add_cohort:
                anon_seq = np.ones((previous + posterior, 1)) * anon_id[index]
                sample_seq_id = np.hstack((date_seq, id_seq, group_seq, anon_seq, one_seq_posteriors, valence_seq))
                complete_cols = ['date_time', 'user', 'id_group', 'anon'] + state_columns + ['valence']

            else:
                sample_seq_id = np.hstack((date_seq, id_seq, group_seq, one_seq_posteriors, valence_seq))
                complete_cols = ['date_time', 'user', 'id_group'] + state_columns + ['valence']

            patient_states_seq = np.vstack((patient_states_seq, sample_seq_id))


    #print('There were', not_complete, 'samples with not enough previous sequences')
    print('Total available indices per question: ', tot_ind_perquestion)

    patient_states_seq = patient_states_seq[1:, :]
    posteriors_sequences_df = pd.DataFrame(patient_states_seq, columns=complete_cols)

    return posteriors_sequences_df


hmm = pickle.load(open(hmm_path + '/models/hmm_7_states_valence_train_complete.p', 'rb'))
padding_vector=hmm.pi # hmm statates priors as padding vecor

complete_nan=False  # True for transformer training, unsupervised; False: classfier
add_ValenceDistr=False
question='emotions_valence_pred' #q29q30 

# paths
#dataset_names=['daily_train_trans_standardized.csv','daily_train_class_standardized.csv']

dataset_names=['daily_train_class_standardized']
for name_norm in dataset_names:
    name=name_norm+'_imp_normalizedprobs_log'
    path_imputed_df=module_path + '/data/daily_sum/'+name
  
    #df_train = pd.read_csv(module_path + '/data/hmm_imp_class_normalizedprobs_log.csv')
    df = pd.read_csv(path_imputed_df)
    users=df['id'].unique()
    df['id'].astype('int64')
    df_train = df[df['id'].isin(users)]

    df_train = df_train[df_train['id'].isin(users)]

    if complete_nan:
      df_train[question] = df_train[question].fillna(-1)

    state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)]
    complete_cols=df_train.columns
    df_train = df_train.sort_values(by=['id', 'date'])

    X_train_test= df_to_list(df_train, complete_cols) # convert to list by patient

    id_index=0
    column_name = 'p(s_0|x_t)'
    posteriors_indexes = df_train.columns.get_loc(column_name)
    print('posterior indexes: ',posteriors_indexes)
    question='emotions_valence_pred' # insert the name of target varable 
    target_index = df_train.columns.get_loc(question) # to take anser 5 from questionary as target
    print('target indexes: ',target_index)

    # Generate group sequence
    # N previous (days, hours...,) + N posteriors 
    previous=31
    posterior=0
    posteriors_sequence=generate_group_sequences(X_train_test,previous,posterior,state_columns,id_index,posteriors_indexes,target_index,add_ValenceDistr=add_ValenceDistr,padding_vector=padding_vector)


    save_path=module_path+"/data/sequences_posteriors/posterior_log_"+str(previous)+"prev_"+str(name)+'_'+str(question)+".csv"
    #save_path=module_path+"/data/sequences_posteriors/posterior_bygroups_TMC_log_normalized_31prev_NoNanValence.csv"

    print(save_path)
    posteriors_sequence.to_csv(save_path, index=False)
