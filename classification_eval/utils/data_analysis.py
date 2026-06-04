

import pandas as pd
import multiprocessing as mp
import pandas as pd
import multiprocessing as mp
import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot


def valence_max_counts_variability(df_train,labels):

    #df_anon=df_train[df_train['service_anon']==anon]
    #df_anon=df_anon.drop('service_anon',axis=1)
    id_grouped=df_train.groupby('id')
    datasets = {}
    results={}
    max_group_counts={}
    max_group_ids={}

    # Iterate through the groups
    for patient_id, group_data in id_grouped:
        # Store each group's data as a dataset in the dictionary
        datasets[patient_id] = group_data
        non_nan_mask = ~group_data['emotions_valence_pred'].isna()

        # Use the cumsum method to create a group ID for consecutive non-NaN values within each patient
        group_id = (non_nan_mask != non_nan_mask.shift(fill_value=False)).cumsum()

        # Calculate the number of samples in each group within each patient
        group_counts = group_data.groupby([group_id])['emotions_valence_pred'].transform('count')

        # Filter the DataFrame to get consecutive non-NaN rows
        result_df = group_data[non_nan_mask]

        # Add the 'group_id' and 'group_count' columns to the result DataFrame
        result_df['group_id'] = group_id[non_nan_mask]
        result_df['group_count'] = group_counts[non_nan_mask]

        # Calculate the maximum group count for the patient
        max_count = result_df['group_count'].max()
        max_group_counts[patient_id] = max_count

        if pd.notna(max_count):
            max_count_row = result_df.loc[result_df['group_count'].idxmax()]
            # Get the 'group_id' from the row with the maximum 'group_count'
            max_group_id = max_count_row['group_id']
        else:
            # If 'group_count' is NaN, set max_group_id to NaN
            max_group_id = np.nan

        # Store the 'group_id' in the dictionary
        max_group_ids[patient_id] = max_group_id
        results[patient_id]=result_df


    #patient_list = df_anon['id'].dropna().unique()
    patient_ids=list(max_group_counts.keys())
    patient_df = pd.DataFrame(index=patient_ids)

    # Iterate through each label to create columns for label counts
    for label in labels:
        patient_df[label] = 0

    patient_df

    patient_label_counts = {}
    # Create a dictionary to store the data
    data = {
        'Patient_ID': list(max_group_counts.keys()),
        'Maximum_Group_Count': list(max_group_counts.values()),
        'Maximum_Group_ID': [max_group_ids.get(patient_id, np.nan) for patient_id in max_group_counts.keys()]
    }

    # Create a DataFrame from the dictionary
    result_df = pd.DataFrame(data)

    # Iterate through each patient's results
    for patient_id, result_df_patient in results.items():
        max_id=max_group_ids[patient_id]
        seq_pat_max=result_df_patient[result_df_patient['group_id']==max_id]
        count_dict = {label: 0 for label in labels}

        # Calculate the counts for each label
        label_counts = seq_pat_max['emotions_valence_pred'].value_counts()

        # Update the count_dict with the calculated counts
        count_dict.update(label_counts.to_dict())
        # Add the counts as new columns to the DataFrame
        for label in labels:
            patient_df.at[patient_id,label]=count_dict.get(label)
            
            

    # Reset the index to have 'Patient_ID' as a regular column
    #label_count_df.reset_index(inplace=True)
    patient_df.reset_index(level=0, inplace=True)

    patient_df.rename(columns={'index': 'Patient_ID'}, inplace=True)
    max_results = pd.merge(result_df, patient_df, on='Patient_ID', how='left')

    
    return max_results


def valence_counts_variability(df_train, analysis=True):

    #df_anon = df_train[df_train['service_anon'] == anon]
    #df_anon = df_anon.drop('service_anon', axis=1)
    id_grouped = df_train.groupby('id')
    
    results = []
    
    for patient_id, group_data in id_grouped:
        non_nan_mask = ~group_data['emotions_valence_pred'].isna()
        group_id = (non_nan_mask != non_nan_mask.shift(fill_value=False)).cumsum()
        group_counts = group_data.groupby(group_id)['emotions_valence_pred'].transform('count')
        result_df = group_data[non_nan_mask]
        result_df['group_id'] = group_id[non_nan_mask]
        result_df['group_count'] = group_counts[non_nan_mask]
        
        # Count the number of unique class labels in the group
        class_counts = result_df.groupby(['group_id', 'emotions_valence_pred']).size().unstack(fill_value=0)
        class_counts.columns = [f'count_{label}' for label in class_counts.columns]
        
        # Merge the class count information into the result DataFrame
        result_df = result_df.merge(class_counts, on='group_id', how='left').fillna(0)
        
        results.append(result_df)

    final_result_df = pd.concat(results)

    if analysis:
        final_result_df=final_result_df[['id','group_id','group_count','count_0.0','count_1.0','count_2.0']]
        final_result_df=final_result_df.drop_duplicates()

    return final_result_df

