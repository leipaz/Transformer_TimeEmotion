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


# path to original dataframe

# change thsi to work with each of the splited datasets because the first one is used for hmm train

#save_name_standardized = 'daily_summary_eb2_standardized.csv'

path_original_df=module_path + '/data/daily_sum/daily_summary_pyectoJosu.csv'
save_name_standardized = 'daily_summary_eb2_standardized_pyectoJosu.csv'

path_standarized_df=module_path + '/data/daily_sum/'+save_name_standardized
#save_name_imputation='daily_summary_eb2_imp_probs.csv'
#save_name_normalized='daily_summary_eb2_imp_normalizedprobs_log.csv'

# VARIABLES STANDARIZATION
df=pd.read_csv(path_original_df)
data_names= ['user',	'date_time','steps_steps_total','location_distance','sleep_duration','app_usage_total','location_time_home','location_clusters_count','practiced_sport','emotions_valence_pred']
data_df=df[data_names]

# crop the time related variables to 24 hours.

time_features= ['sleep_duration','app_usage_total','location_time_home']
time_dataset=data_df[time_features]

time_dataset = pd.DataFrame(np.where(time_dataset > 24*60*60, 24*60*60, time_dataset), columns=time_dataset.columns)

#  step count to 30,000 steps per day
steps_dataset=data_df['steps_steps_total']
steps_dataset.loc[steps_dataset > 30000] = 30000 


# distance to 500 km
distance_dataset=data_df['location_distance']
distance_dataset.loc[distance_dataset > 500000] = 500000 

data_df['sleep_duration']=time_dataset['sleep_duration']
data_df['app_usage_total']=time_dataset['app_usage_total']
data_df['location_time_home']=time_dataset['location_time_home']
data_df['steps_steps_total']=steps_dataset
data_df['location_distance']=distance_dataset

# standardized over all patient sequences, 0 mean (SD 1)
columns_to_standardize = ['steps_steps_total', 'location_distance', 'sleep_duration', 'app_usage_total', 'location_time_home', 'location_clusters_count']
scaler = StandardScaler()
data_df[columns_to_standardize] = scaler.fit_transform(data_df[columns_to_standardize])

data_df.to_csv(path_standarized_df, index=False)
print('Done pre processing')
