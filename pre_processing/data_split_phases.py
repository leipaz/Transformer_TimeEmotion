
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

save_name_standardized = 'daily_summary_eb2_standardized.csv'
path_standarized_df=module_path + '/data/daily_sum/'+save_name_standardized

df=pd.read_csv(path_standarized_df)

set_hmm=pd.DataFrame()
set_trans=pd.DataFrame()
set_class=pd.DataFrame()

different_pat=pd.unique(df['user_uid_anon'])
different_cohort=pd.unique(df['service_anon'])

prop=[0.30,0.40,0.30]

for group in different_cohort:

    group_df=df[df['service_anon'] == group]
    ids=pd.unique(group_df['user_uid_anon'])
    num_ids=len(ids)
    num_ids_30=int(num_ids*prop[0])
    num_ids_70=int(num_ids*prop[1])

    ids_30=ids[:num_ids_30]
    ids_30_70=ids[num_ids_30:num_ids_30+num_ids_70]
    ids_70_100=ids[num_ids_30+num_ids_70:]

    df_hmm=group_df[group_df['user_uid_anon'].isin(ids_30)]
    df_trans=group_df[group_df['user_uid_anon'].isin(ids_30_70)]
    df_class=group_df[group_df['user_uid_anon'].isin(ids_70_100)]

    if set_hmm.empty:
        set_hmm = df_hmm
        set_trans = df_trans
        set_class=df_class
    else:
        set_hmm = pd.concat([set_hmm, df_hmm])
        set_trans = pd.concat([set_trans, df_trans])
        set_class=pd.concat([set_class,df_class])


set_hmm.to_csv(module_path + '/data/daily_sum/daily_train_hmm_standardized.csv', index=False)
set_trans.to_csv(module_path + '/data/daily_sum/daily_train_trans_standardized.csv', index=False)
set_class.to_csv(module_path + '/data/daily_sum/daily_train_class_standardized.csv', index=False)
