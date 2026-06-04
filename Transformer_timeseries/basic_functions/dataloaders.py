

import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from Transformer_timeseries import utils
import pandas as pd
import torch
import multiprocessing as mp

def Create_train_val_groups(path_to_dataset,seq_len,split=0.7,target='valence',padded=False):
    print('name: ',target)
    # load training and test data
    dataset = pd.read_csv(path_to_dataset)

    # list of input features

    #feature_columns = ['steps_total', 'distance', 'sleep', 'app_usage', 'home_cluster', 'clusters_count', 'practiced_sport'] # feature columns 
    if padded:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(8)] # prob columns 
    else:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)] # prob columns 
    complete_cols=['date','id','group_id'] + state_columns + [target] 
    continous_var=state_columns

    # dataset.head()

    # create dataloader by groups
    dataset=dataset.reindex(columns=['id','id_group','date']+ state_columns+[target])

    
    total_len=len(dataset)
    train_indx=int((split*total_len//seq_len)*seq_len)
    df_train=dataset.iloc[:train_indx]
    df_val=dataset.iloc[train_indx:]

    groups_train = df_train.groupby('id_group')
    groups_val = df_val.groupby('id_group')

    return groups_train, groups_val

def Create_train_val_groups_fromdf(dataset,seq_len,split=0.7,target='valence',padded=False):
    print('name: ',target)
    

    # list of input features

    #feature_columns = ['steps_total', 'distance', 'sleep', 'app_usage', 'home_cluster', 'clusters_count', 'practiced_sport'] # feature columns 
    if padded:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(8)] # prob columns 
    else:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)] # prob columns 
    complete_cols=['date','id','group_id'] + state_columns + [target] 
    continous_var=state_columns

    # dataset.head()

    # create dataloader by groups
    dataset=dataset.reindex(columns=['id','id_group','date']+ state_columns+[target])

    
    total_len=len(dataset)
    train_indx=int((split*total_len//seq_len)*seq_len)
    df_train=dataset.iloc[:train_indx]
    df_val=dataset.iloc[train_indx:]

    groups_train = df_train.groupby('id_group')
    groups_val = df_val.groupby('id_group')

    return groups_train, groups_val


def Create_train_val_groups_probs_data_missingmask(
    path_to_dataset, seq_len, split=0.7, target='emotions_valence_pred', padded=False):
    print('Target column:', target)
    
    # Cargar el dataset
    dataset = pd.read_csv(path_to_dataset)
    
    # Definir columnas de probabilidades y columnas adicionales
    if padded:
        state_columns = ['p(s_' + str(i) + '|x_t)' for i in range(8)]  # Columnas de probabilidades
    else:
        state_columns = ['p(s_' + str(i) + '|x_t)' for i in range(7)]  # Columnas de probabilidades
    
    # Definir columnas para el decoder
    decoder_columns = [
        "steps_steps_total", "location_distance", "sleep_duration", 
        "app_usage_total", "location_time_home", "location_clusters_count", 
        "practiced_sport"
    ]
    
    # Mask column names
    decoder_mask_columns = [
        "steps_steps_total_missing", "location_distance_missing", 
        "sleep_duration_missing", "app_usage_total_missing", 
        "location_time_home_missing", "location_clusters_count_missing", 
        "practiced_sport_missing"
    ]
    
    # Keep required columns
    complete_cols = (
        ['date', 'id', 'id_group'] + state_columns + 
        decoder_columns + decoder_mask_columns + [target]
    )
    
    # Reorganizar las columnas en el dataset
    dataset = dataset.reindex(columns=complete_cols)
    
    # Train/validation split
    total_len = len(dataset)
    train_indx = int((split * total_len // seq_len) * seq_len)  # Asegurar divisibilidad por seq_len
    df_train = dataset.iloc[:train_indx]
    df_val = dataset.iloc[train_indx:]
    
    # Agrupar por 'id_group'
    groups_train = df_train.groupby('id_group')
    groups_val = df_val.groupby('id_group')
    
    return groups_train, groups_val


def Create_train_val_groups_Database(dataset,seq_len,split=0.7,target='valence',padded=False):


    #feature_columns = ['steps_total', 'distance', 'sleep', 'app_usage', 'home_cluster', 'clusters_count', 'practiced_sport'] # feature columns 
    if padded:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(8)] # prob columns 
    else:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)] # prob columns 
    complete_cols=['date','id','group_id'] + state_columns + [target] 
    continous_var=state_columns

    # dataset.head()

    # create dataloader by groups
    dataset=dataset.reindex(columns=['id','id_group','date']+ state_columns+[target])

    
    total_len=len(dataset)
    train_indx=int((split*total_len//seq_len)*seq_len)
    df_train=dataset.iloc[:train_indx]
    df_val=dataset.iloc[train_indx:]

    groups_train = df_train.groupby('id_group')
    groups_val = df_val.groupby('id_group')

    return groups_train, groups_val

def Create_train_val_groups_includeValDistr(path_to_dataset,seq_len,split=0.7,target=['0','1','2','valence'],padded=False):
    print('name: ',target)
    # load training and test data
    dataset = pd.read_csv(path_to_dataset)

    # list of input features

    #feature_columns = ['steps_total', 'distance', 'sleep', 'app_usage', 'home_cluster', 'clusters_count', 'practiced_sport'] # feature columns 
    if padded:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(8)] # prob columns 
    else:
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)] # prob columns 
    complete_cols=['date','id','group_id'] + state_columns + target
    continous_var=state_columns

    # dataset.head()

    # create dataloader by groups
    dataset=dataset.reindex(columns=['id','id_group','date']+ state_columns+target)

    
    total_len=len(dataset)
    train_indx=int((split*total_len//seq_len)*seq_len)
    df_train=dataset.iloc[:train_indx]
    df_val=dataset.iloc[train_indx:]

    groups_train = df_train.groupby('id_group')
    groups_val = df_val.groupby('id_group')

    return groups_train, groups_val

    

class MultiTemporalDataset_3subsets(Dataset):
    def __init__(self, groups, sequence_length,enc_len):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        for name, group in groups:
            data = group.iloc[:, 3:-1].to_numpy()  # get from the date column
            
            self.groups.append((name, data))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
    
        return data[:self.enc_len], data[self.enc_len-1:self.sequence_length-1],data[self.enc_len:self.sequence_length]

    def __len__(self):
      return len(self.groups)
  
  
  

class MultiTemporalDataset_probs_data_missingmask(Dataset):
    def __init__(self, groups, sequence_length, enc_len, data_dec='real_data'):
        self.sequence_length = sequence_length
        self.enc_len = enc_len
        self.target_len = sequence_length - enc_len
        self.groups = []

        # Continuous and categorical columns
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)]
        
        continuous_columns = [
            "steps_steps_total", "location_distance", "sleep_duration", 
            "app_usage_total", "location_time_home", "location_clusters_count","practiced_sport"
        ]
        

        if data_dec == 'real_data':
            decoder_columns = continuous_columns
        
        elif data_dec == 'hidden_states':
            decoder_columns=state_columns
        else:
            raise ValueError('Not specified columns for decoder.')

        decoder_mask_columns= [col + "_missing" for col in continuous_columns]
        

        for name, group in groups:
            # Encoder continuous/categorical inputs
            
            encoder_data = group[state_columns].to_numpy()

            # Decoder continuous/categorical inputs
            decoder_data = group[decoder_columns].to_numpy()
            decoder_mask = group[decoder_mask_columns].to_numpy()

            # Agregar datos procesados al grupo
            self.groups.append({
                "name": name,
                "encoder_data": encoder_data,
                "decoder_data": decoder_data,
                "decoder_mask": decoder_mask,
            })

    def __getitem__(self, index):
        # Obtener datos del grupo seleccionado
        group = self.groups[index]

        # Encoder: first enc_len days
        enc_data = group["encoder_data"][:self.enc_len]

        # Decoder: days enc_len-1 through sequence_length-1
        dec_data = group["decoder_data"][self.enc_len - 1:self.sequence_length - 1]
        dec_mask = group["decoder_mask"][self.enc_len - 1:self.sequence_length - 1]

        # Target: shifted decoder window
        targets = group["decoder_data"][self.enc_len:self.sequence_length]
        target_mask = group["decoder_mask"][self.enc_len:self.sequence_length]

        return (
            enc_data,       # Variables continuas del encoder
            dec_data,        # Encoder categorical features
            targets,
            dec_mask,
            target_mask
            
        )

    def __len__(self):
        return len(self.groups)
    
class MultiTemporalDataset_probs_(Dataset):
    def __init__(self, groups, sequence_length, enc_len, data_dec='real_data'):
        self.sequence_length = sequence_length
        self.enc_len = enc_len
        self.target_len = sequence_length - enc_len
        self.groups = []

        # Continuous and categorical columns
        state_columns = ['p(s_' + str(int(i)) + '|x_t)' for i in range(7)]
        
        continuous_columns = [
            "steps_steps_total", "location_distance", "sleep_duration", 
            "app_usage_total", "location_time_home", "location_clusters_count","practiced_sport"
        ]
        

        if data_dec == 'real_data':
            decoder_columns = continuous_columns
        
        elif data_dec == 'hidden_states':
            decoder_columns=state_columns
        else:
            raise ValueError('Not specified columns for decoder.')

        decoder_mask_columns= [col + "_missing" for col in continuous_columns]
        

        for name, group in groups:
            # Encoder continuous/categorical inputs
            
            encoder_data = group[state_columns].to_numpy()

            # Decoder continuous/categorical inputs
            decoder_data = group[decoder_columns].to_numpy()
            decoder_mask = group[decoder_mask_columns].to_numpy()

            # Agregar datos procesados al grupo
            self.groups.append({
                "name": name,
                "encoder_data": encoder_data,
                "decoder_data": decoder_data,
                "decoder_mask": decoder_mask,
            })

    def __getitem__(self, index):
        # Obtener datos del grupo seleccionado
        group = self.groups[index]

        # Encoder: first enc_len days
        enc_data = group["encoder_data"][:self.enc_len]

        # Decoder: days enc_len-1 through sequence_length-1
        dec_data = group["decoder_data"][self.enc_len - 1:self.sequence_length - 1]
        dec_mask = group["decoder_mask"][self.enc_len - 1:self.sequence_length - 1]

        # Target: shifted decoder window
        targets = group["decoder_data"][self.enc_len:self.sequence_length]
        target_mask = group["decoder_mask"][self.enc_len:self.sequence_length]

        return (
            enc_data,       # Variables continuas del encoder
            dec_data,        # Encoder categorical features
            targets,
            dec_mask,
            target_mask
            
        )

    def __len__(self):
        return len(self.groups)

class MultiTemporalDataset_3subsets_firstUniform(Dataset):
    def __init__(self, groups, sequence_length,enc_len):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        for name, group in groups:
            data = group.iloc[:, 3:-1].to_numpy()  # get from the date column
            
            self.groups.append((name, data))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
        data_enc=data
        
        #print('data: ', data)
        #print('data len I: ',data[:self.enc_len] )
        
    
        #constant_value = 1/N
    
        #torch.log(torch.tensor(constant_value, dtype=torch.float64)) * 
        dec=data[self.enc_len-1:self.sequence_length-1]
        enc_in=data_enc[:self.enc_len+1]
        m_size=dec.shape[1]
     
        #print('data len II: ',data[:self.enc_len] )
        log_uniform_distribution = torch.log(torch.zeros((1, m_size), dtype=torch.float64))
        dec[0,:]=log_uniform_distribution

        #print('data len III: ',data[:self.enc_len] )
        #print(dec.shape)
        #print('dec: ',dec)
        #print('enc: ',enc)

        
        return enc_in, dec,data[self.enc_len:self.sequence_length]

    
    def __len__(self):
      return len(self.groups)


class MultiTemporalDataset_probs_data_missingmaskEnc(Dataset):
    def __init__(self, groups, sequence_length, enc_len, data_dec='real_data'):
        self.sequence_length = sequence_length
        self.enc_len = enc_len
        self.target_len = sequence_length - enc_len
        self.groups = []

        # Continuous and categorical columns
        continuous_columns = [
            "steps_steps_total", "location_distance", "sleep_duration", 
            "app_usage_total", "location_time_home", "location_clusters_count"
        ]
        categorical_columns = ["practiced_sport"]

        if data_dec == 'real_data':
            decoder_columns_cont = continuous_columns
            decoder_columns_cat = categorical_columns
        elif data_dec == 'hidden_states':
            print("Hidden states no soportados con columnas separadas.")
            return
        else:
            raise ValueError('Not specified columns for decoder.')

        decoder_mask_columns_cont = [col + "_missing" for col in continuous_columns]
        decoder_mask_columns_cat = [col + "_missing" for col in categorical_columns]

        for name, group in groups:
            # Encoder continuous/categorical inputs
            encoder_data_cont = group[continuous_columns].to_numpy()
            encoder_data_cat = group[categorical_columns].to_numpy()
            encoder_mask_cont = group[decoder_mask_columns_cont].to_numpy()
            encoder_mask_cat = group[decoder_mask_columns_cat].to_numpy()

            # Decoder continuous/categorical inputs
            decoder_data_cont = group[decoder_columns_cont].to_numpy()
            decoder_data_cat = group[decoder_columns_cat].to_numpy()
            decoder_mask_cont = group[decoder_mask_columns_cont].to_numpy()
            decoder_mask_cat = group[decoder_mask_columns_cat].to_numpy()

            # Agregar datos procesados al grupo
            self.groups.append({
                "name": name,
                "encoder_data_cont": encoder_data_cont,
                "encoder_data_cat": encoder_data_cat,
                "encoder_mask_cont": encoder_mask_cont,
                "encoder_mask_cat": encoder_mask_cat,
                "decoder_data_cont": decoder_data_cont,
                "decoder_data_cat": decoder_data_cat,
                "decoder_mask_cont": decoder_mask_cont,
                "decoder_mask_cat": decoder_mask_cat,
            })

    def __getitem__(self, index):
        # Obtener datos del grupo seleccionado
        group = self.groups[index]

        # Encoder: first enc_len days
        en_cont = group["encoder_data_cont"][:self.enc_len]
        en_cat = group["encoder_data_cat"][:self.enc_len]
        enc_mask_cont = group["encoder_mask_cont"][:self.enc_len]
        enc_mask_cat = group["encoder_mask_cat"][:self.enc_len]

        # Decoder: days enc_len-1 through sequence_length-1
        dec_cont = group["decoder_data_cont"][self.enc_len - 1:self.sequence_length - 1]
        dec_cat = group["decoder_data_cat"][self.enc_len - 1:self.sequence_length - 1]
        dec_mask_cont = group["decoder_mask_cont"][self.enc_len - 1:self.sequence_length - 1]
        dec_mask_cat = group["decoder_mask_cat"][self.enc_len - 1:self.sequence_length - 1]

        # Target: shifted decoder window
        targets = group["decoder_data_cont"][self.enc_len:self.sequence_length]
        target_mask = group["decoder_mask_cont"][self.enc_len:self.sequence_length]

        return (
            en_cont,       # Variables continuas del encoder
            en_cat,        # Encoder categorical features
            dec_cont,      # Variables continuas del decoder
            dec_cat,       # Decoder categorical features
            targets,       # Targets continuos
            enc_mask_cont, # Encoder continuous mask
            enc_mask_cat,  # Encoder categorical mask
            dec_mask_cont, # Decoder continuous mask
            dec_mask_cat,  # Decoder categorical mask
            target_mask    # Target mask
        )

    def __len__(self):
        return len(self.groups)


class MultiTemporalDataset_3subsets_firstUniform(Dataset):
    def __init__(self, groups, sequence_length,enc_len):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        for name, group in groups:
            data = group.iloc[:, 3:-1].to_numpy()  # get from the date column
            
            self.groups.append((name, data))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
        data_enc=data
        
        #print('data: ', data)
        #print('data len I: ',data[:self.enc_len] )
        
    
        #constant_value = 1/N
    
        #torch.log(torch.tensor(constant_value, dtype=torch.float64)) * 
        dec=data[self.enc_len-1:self.sequence_length-1]
        enc_in=data_enc[:self.enc_len+1]
        m_size=dec.shape[1]
     
        #print('data len II: ',data[:self.enc_len] )
        log_uniform_distribution = torch.log(torch.zeros((1, m_size), dtype=torch.float64))
        dec[0,:]=log_uniform_distribution

        #print('data len III: ',data[:self.enc_len] )
        #print(dec.shape)
        #print('dec: ',dec)
        #print('enc: ',enc)

        
        return enc_in, dec,data[self.enc_len:self.sequence_length]

    
    def __len__(self):
      return len(self.groups)


class MultiTemporalDataset_3subsets_labels(Dataset):

    # .the dataloader returns the encoder, decder and target batches and one label per sequence. 
    
    def __init__(self, groups, sequence_length,enc_len):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        self.group_labels=[]
        for name, group in groups:
         
            data = group.iloc[:, 3:-1].to_numpy()  # get from the date column
            labels= group.iloc[:, -1].to_numpy()
            
            self.groups.append((name, data))
            self.group_labels.append((name, labels))

    def __getitem__(self, index):
        
        group_id, data = self.groups[index]
        group_id, label = self.group_labels[index]
        #print('group: ',group_id)
    
        return data[:self.enc_len], data[self.enc_len-1:self.sequence_length-1],data[self.enc_len:self.sequence_length],label[0]

    def __len__(self):
      return len(self.groups)

class MultiTemporalDataset_3subsets_labels_sorted(Dataset):
    def __init__(self, groups, sequence_length, enc_len):
        self.sequence_length = sequence_length
        self.enc_len = enc_len
        self.target_len = sequence_length - enc_len
        self.groups = sorted(groups, key=lambda x: x[0])  # Sort groups by group_id
        self.group_labels = []

        for name, group in self.groups:
            data = group.iloc[:, 3:-1].to_numpy()
            labels = group.iloc[:, -1].to_numpy()
            self.group_labels.append((name, labels))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
        #print('index: ', index)
        #print('group id: ', group_id)
        group_id, label = self.group_labels[index]
        return (
            data[:self.enc_len],
            data[self.enc_len - 1 : self.sequence_length - 1],
            data[self.enc_len : self.sequence_length],
            label[0],
        )

    def __len__(self):
        return len(self.groups)

import numpy as np
from Transformer_timeseries import utils


class MultiTemporalDataset_TestMetrics(Dataset):
    

    def __init__(self, groups, sequence_length,enc_len,include_labels=False):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        self.group_labels=[]
        self.include_labels=include_labels
        for name, group in groups:
            data = group.iloc[:, 3:10].to_numpy()  # get from the datee column
            labels= group.iloc[:, -1].to_numpy()
        
            
            self.groups.append((name, data))
            self.group_labels.append((name, labels))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
        group_id, label = self.group_labels[index]

        if self.include_labels:
            
            return data[:self.enc_len], data[self.enc_len-1:self.sequence_length-1],data[self.enc_len:],label[0]
        else:
            return data[:self.enc_len], data[self.enc_len-1:self.sequence_length-1],data[self.enc_len:]


    def __len__(self):
      return len(self.groups)

class MultiTemporalDataset_TestMetrics_paddingDec(Dataset):
    

    def __init__(self, groups, sequence_length,enc_len,include_labels=False,first_uniform=False):
        self.sequence_length=sequence_length
        self.enc_len=enc_len
        self.target_len=sequence_length-enc_len
        self.groups = []
        self.group_labels=[]
        self.include_labels=include_labels
        self.first_uniform=first_uniform
        for name, group in groups:
            data = group.iloc[:, 3:10].to_numpy()  # get from the datee column
            labels= group.iloc[:, -1].to_numpy()
        
            
            self.groups.append((name, data))
            self.group_labels.append((name, labels))

    def __getitem__(self, index):
        group_id, data = self.groups[index]
        group_id, label = self.group_labels[index]
      
        
        data_len=data.shape[0]

        dec_available=data_len - self.enc_len + 1
        #print('available: ', dec_available)
        dec_len=self.sequence_length-self.enc_len
        enc=data[:self.enc_len]


        if dec_available<dec_len:
            pad_len=dec_len-dec_available
            #print('pad len: ',pad_len)
            dec=data[self.enc_len-1:]
            tgt=data[self.enc_len:]
            zeros_tensor_dec = np.zeros((pad_len, 7))
            zeros_tensor_tgt = np.zeros((pad_len+1, 7))
            dec = np.concatenate([dec, zeros_tensor_dec], axis=0)
            tgt = np.concatenate([tgt, zeros_tensor_tgt], axis=0)

        else:
            dec=data[self.enc_len-1:self.sequence_length-1]
            tgt=data[self.enc_len:]
            # Concatenate the tensors along dimension 0
            
        if self.first_uniform:
            N=dec.shape[1]
            constant_value = (1/N)
            log_uniform_distribution = torch.zeros((1, N), dtype=torch.float64)
            #torch.log(torch.tensor(constant_value, dtype=torch.float64)) *
            dec[0,:]=log_uniform_distribution
        
        '''
        print('dec available: ', dec_available)
        print('dec_len: ',dec_len)
        print('pad len:', pad_len)
        print('decoder')
        print(dec.shape)
        print(dec)
        print('target')
        print(dec.shape)
        print(tgt)
        '''

        if self.include_labels:
            
            return enc,dec,tgt,label[0]
        else:
            return enc, dec,tgt


    def __len__(self):
      return len(self.groups)


def create_dataloaders(groups_train,groups_val,batch_size,sequence_length,enc_len):
    # create dataset and dataloader
    dataset_train = MultiTemporalDataset_3subsets(groups_train, sequence_length,enc_len)
    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=True,drop_last=True)

    dataset_val = MultiTemporalDataset_3subsets(groups_val, sequence_length,enc_len)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=True,drop_last=True)
    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub

def create_dataloaders_probs_data_missingmask(groups_train,groups_val,batch_size,sequence_length,enc_len,data_dec='real_data'):
    # create dataset and dataloader_
    dataset_train = MultiTemporalDataset_probs_data_missingmask(groups_train, sequence_length,enc_len,data_dec=data_dec)
    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=True,drop_last=True)

    dataset_val = MultiTemporalDataset_probs_data_missingmask(groups_val, sequence_length,enc_len,data_dec=data_dec)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=True,drop_last=True)
    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub

def create_dataloaders_probs_data_missingmaskEnc(groups_train,groups_val,batch_size,sequence_length,enc_len,data_dec='real_data'):
    # create dataset and dataloader_
    dataset_train = MultiTemporalDataset_probs_data_missingmaskEnc(groups_train, sequence_length,enc_len,data_dec=data_dec)
    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=True,drop_last=True)

    dataset_val = MultiTemporalDataset_probs_data_missingmaskEnc(groups_val, sequence_length,enc_len,data_dec=data_dec)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=True,drop_last=True)
    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub


def create_dataloaders_TestMetrics(groups_train,groups_val,batch_size,sequence_length,enc_len,include_labels=False):
    # create dataset and dataloader

    if include_labels:
        dataset_train = MultiTemporalDataset_TestMetrics(groups_train, sequence_length,enc_len,include_labels=True)
        dataset_val = MultiTemporalDataset_TestMetrics(groups_val, sequence_length,enc_len,include_labels=True)
    else:
         dataset_train = MultiTemporalDataset_TestMetrics(groups_train, sequence_length,enc_len)
         dataset_val = MultiTemporalDataset_TestMetrics(groups_val, sequence_length,enc_len)

    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=True,drop_last=True)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=True,drop_last=True)

    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub

def create_dataloaders_TestMetrics_paddingDec(groups_train,groups_val,batch_size,sequence_length,enc_len,include_labels=False,shuffle=True,first_uniform=False):
    # create dataset and dataloader

    if include_labels:
        dataset_train = MultiTemporalDataset_TestMetrics_paddingDec(groups_train, sequence_length,enc_len,include_labels=True,first_uniform=first_uniform)
        dataset_val = MultiTemporalDataset_TestMetrics_paddingDec(groups_val, sequence_length,enc_len,include_labels=True,first_uniform=first_uniform)
    else:
         dataset_train = MultiTemporalDataset_TestMetrics_paddingDec(groups_train, sequence_length,enc_len)
         dataset_val = MultiTemporalDataset_TestMetrics_paddingDec(groups_val, sequence_length,enc_len)


    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=shuffle,drop_last=True)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=shuffle,drop_last=True)

    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub

def create_dataloaders_labels(groups_train,groups_val,batch_size,sequence_length,enc_len,TestMetric=False,shuffle=True):
    # create dataset and dataloader
    if TestMetric:
        dataset_train = MultiTemporalDataset_3subsets_labels(groups_train, sequence_length,enc_len)
        dataset_val = MultiTemporalDataset_3subsets_labels(groups_val, sequence_length,enc_len)
    else:
        dataset_train = MultiTemporalDataset_3subsets_labels(groups_train, sequence_length,enc_len)
        dataset_val = MultiTemporalDataset_3subsets_labels(groups_val, sequence_length,enc_len)

    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=shuffle,drop_last=True)

    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=shuffle,drop_last=True)
    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub

def create_dataloaders_firstuniform (groups_train,groups_val,batch_size,sequence_length,enc_len,shuffle=True):
    
    # create dataset and dataloader
    dataset_train = MultiTemporalDataset_3subsets_firstUniform(groups_train, sequence_length,enc_len)
    dataloader_train_sub = DataLoader(dataset_train, batch_size=batch_size, shuffle=shuffle,drop_last=True)

    dataset_val = MultiTemporalDataset_3subsets_firstUniform(groups_val, sequence_length,enc_len)
    dataloader_val_sub = DataLoader(dataset_val, batch_size=batch_size, shuffle=shuffle,drop_last=True)
    return dataset_train, dataloader_train_sub,dataset_val,dataloader_val_sub
