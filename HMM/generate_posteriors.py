
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
hmm_path = setup_paths.hmm_path


import pandas as pd
import os
import sys
import torch
import torch.nn as nn
import numpy as np
import time
import math
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from HMM.src.utils.data_utils import load_and_impute, df_to_list
from HMM.src.utils.ts_dataset import TimeseriesDataset


# Random seeds
torch.manual_seed(0)
np.random.seed(0)

# Run settings
question = 'emotions_valence_pred'
previous = 31
name = 'daily_summary_eb2_standardized_pyectoJosu_imp_normalizedprobs_log_fechasseguidas'  
path_imputed = module_path + '/data/daily_sum/' + name
save_name = name
save_path = module_path + f"data/sequences_posteriors/posterior_log_dates_{previous}prev_{save_name}_{question}.csv"

# Load imputed daily summaries
df_norm = pd.read_csv(path_imputed + '.csv')
df = df_norm.copy()
df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')

# Posterior sequence generation
expanded_data = []
fechas_descartadas = []

for user_id in df['id'].unique():
    user_data_all = df[df['id'] == user_id].sort_values(by='date')

    all_dates = user_data_all['date'].unique()
    group_counter = 0

    for current_date in all_dates:
        date_range = pd.date_range(end=current_date, periods=previous, freq='D')
        user_data_prior = user_data_all[user_data_all['date'].isin(date_range)].copy()

        if len(user_data_prior) == previous:
            # Use valence label when present; else -1 (pad)
            matching = user_data_all[user_data_all['date'] == current_date]
            if not matching.empty and not pd.isna(matching.iloc[0][question]):
                valence_value = matching.iloc[0][question]
            else:
                valence_value = -1  # <--- PAD TOKEN

            user_data_prior['valence'] = valence_value
            user_data_prior['id_group'] = f"{user_id}_{str(group_counter).zfill(2)}"

            user_data_prior = user_data_prior[['date', 'id', 'id_group',
                                               'p(s_0|x_t)', 'p(s_1|x_t)', 'p(s_2|x_t)', 
                                               'p(s_3|x_t)', 'p(s_4|x_t)', 'p(s_5|x_t)', 
                                               'p(s_6|x_t)', 'valence',
                                               'steps_steps_total', 'location_distance', 'sleep_duration',
                                               'app_usage_total', 'location_time_home', 'location_clusters_count',
                                               'practiced_sport', 'emotions_valence_pred']]
            
            expanded_data.append(user_data_prior)
            group_counter += 1
        else:
            fechas_descartadas.append({
                'id': user_id,
                'date': current_date,
                'dias_disponibles': len(user_data_prior)
            })

# Save posterior sequences
result_df = pd.concat(expanded_data, ignore_index=True)
result_df['date_time_count'] = result_df.groupby('id_group').cumcount()

print(save_path)
result_df.to_csv(save_path, index=False)
print('Posteriors saved at:', save_path)

# Save discarded dates (insufficient history)
fechas_descartadas_df = pd.DataFrame(fechas_descartadas)
discard_path = save_path.replace(".csv", "_DESCARTADAS.csv")
fechas_descartadas_df.to_csv(discard_path, index=False)
print(f"Discarded dates saved at: {discard_path}")
