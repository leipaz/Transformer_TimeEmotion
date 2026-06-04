import os
from scipy.stats import entropy


import torch
import torch.nn as nn
import numpy as np
import time
import math
import joblib
from matplotlib import pyplot
from Transformer_timeseries.basic_functions import dataloaders, metrics_plots,transformers,classification_func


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


import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import entropy
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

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

def plot_sequence_evol(metric,y_train_diff,label_axis,save_name,probs_subplot=False,save_fig=False):
    # Plot the JS distances and probabilities
    plt.figure(figsize=(10, 6))

    # Subplot 1: JS Distance
    plt.subplot(2, 1, 1)
    plt.plot(metric, label=label_axis)
    # Add bar plot for y_train_diff
    plt.bar(range(1, len(y_train_diff) + 1), y_train_diff, alpha=0.5, color='gray', label='emotion change')
    plt.xlabel('Day')
    plt.ylabel(label_axis)
    plt.legend()

    if probs_subplot:
        # Subplot 2: Probabilities and Differences for Each Day
        plt.subplot(2, 1, 2)
        for emotion in range(3):
            plt.plot(probabilities_series[:, emotion], label=f'Emotion {emotion}')

        plt.xlabel('Day')
        plt.ylabel('Probability / |y_train_diff|')
        plt.legend()

    plt.tight_layout()
    if save_fig:
        plt.savefig(setup_paths.PLOTS_EVOLUTION + os.sep+save_name+'.png', format='png', dpi=300, bbox_inches='tight')
        
    
    plt.show()
    
def plot_sequence_evol_both(metric1, metric2, y_train_diff, label_axis1, label_axis2, save_path, probs_subplot=False, probabilities_series=None, save_fig=False):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(15, 5))

    plt.plot(metric1, label=label_axis1, color='blue', linewidth=2.5)
    plt.plot(metric2, label=label_axis2, color='orange', linewidth=2.5)

    plt.bar(range(1, len(y_train_diff) + 1), y_train_diff, alpha=0.5, color='gray', label='emotion change')

    plt.xlabel('Day')
    plt.ylabel('Metric Value')
    plt.legend()

    if probs_subplot and probabilities_series is not None:
        ax2 = plt.gca().twinx()
        for emotion in range(probabilities_series.shape[1]):
            ax2.plot(probabilities_series[:, emotion], linestyle='--', label=f'Emotion {emotion}', alpha=0.7, linewidth=1.5)
        ax2.set_ylabel('Probability')
        ax2.legend(loc='upper right')

    plt.tight_layout()

    if save_fig and save_path:
        plt.savefig(save_path, format='png', dpi=300, bbox_inches='tight')
        plt.close()  # Release figure memory

def compute_roc(real_changes,entropies,save_name,title='ROC Change Detection - Entropy, RF',show_thres=False,save_fig=False):

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(real_changes, entropies)

    # Compute AUC score
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')

    if show_thres:
        # Display thresholds on the ROC curve
        num_thresholds = min(8, len(thresholds))
        threshold_indices = [int(i * (len(thresholds) - 1) / (num_thresholds - 1)) for i in range(num_thresholds)]
        for i in threshold_indices:
            plt.text(fpr[i], tpr[i], f'Threshold: {thresholds[i]:.2f}', fontsize=8, verticalalignment='bottom')
            
    if save_fig:
        plt.savefig(setup_paths.PLOTS_EVOLUTION + os.sep+save_name+'.png', format='png', dpi=300)
        
    plt.show()
    
def compute_2rocs(real_changes, entropies_1, entropies_2, save_name, title='ROC Change Detection - Entropy, RF', show_thres=False, save_fig=False):
    plt.figure()
    
    # Compute ROC curve for the first set of entropies
    fpr_1, tpr_1, thresholds_1 = roc_curve(real_changes, entropies_1)
    roc_auc_1 = auc(fpr_1, tpr_1)
    plt.plot(fpr_1, tpr_1, lw=2, label='JS Divergence (AUC = %0.2f)' % roc_auc_1)
    
    # Compute ROC curve for the second set of entropies
    fpr_2, tpr_2, thresholds_2 = roc_curve(real_changes, entropies_2)
    roc_auc_2 = auc(fpr_2, tpr_2)
    plt.plot(fpr_2, tpr_2, lw=2, label='Entropy (AUC = %0.2f)' % roc_auc_2)

    # Plot reference line
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')

    if show_thres:
        # Display thresholds on the ROC curve for the first set of entropies
        num_thresholds = min(8, len(thresholds_1))
        threshold_indices = [int(i * (len(thresholds_1) - 1) / (num_thresholds - 1)) for i in range(num_thresholds)]
        for i in threshold_indices:
            plt.text(fpr_1[i], tpr_1[i], f'Threshold: {thresholds_1[i]:.2f}', fontsize=8, verticalalignment='bottom')

    if save_fig:
        plt.savefig(setup_paths.PLOTS_EVOLUTION + os.sep+save_name+'.png', format='png', dpi=300)
        
    plt.show()
    
def compute_6rocs(real_changes_global, js_global, ent_global,real_changes_mental, js_mental, ent_mental,real_changes_nomental, js_nomental, ent_nomental, save_name, title='ROC Change Detection - Entropy, RF', show_thres=False, save_fig=False):
    plt.figure(figsize=(10, 6))
    
    # Compute ROC curve for the first set of entropies
    fpr_1, tpr_1, thresholds_1 = roc_curve(real_changes_mental, js_mental)
    roc_auc_1 = auc(fpr_1, tpr_1)
    plt.plot(fpr_1, tpr_1, lw=2, color='green', label='JS Divergence (Mental dis.) (AUC = %0.2f)' % roc_auc_1)
    
    # Compute ROC curve for the second set of entropies
    fpr_2, tpr_2, thresholds_2 = roc_curve(real_changes_mental, ent_mental)
    roc_auc_2 = auc(fpr_2, tpr_2)
    plt.plot(fpr_2, tpr_2, lw=2,linestyle='dashed', color='green', label='Entropy (Mental dis.) (AUC = %0.2f)' % roc_auc_2)

    fpr_3, tpr_3, thresholds_3 = roc_curve(real_changes_nomental, js_nomental)
    roc_auc_3 = auc(fpr_3, tpr_3)
    plt.plot(fpr_3, tpr_3, lw=2,color='orange', label='JS Divergence (No mental dis.) (AUC = %0.2f)' % roc_auc_3)
    
    fpr_4, tpr_4, thresholds_4 = roc_curve(real_changes_nomental, ent_nomental)
    roc_auc_4 = auc(fpr_4, tpr_4)
    plt.plot(fpr_4, tpr_4, lw=2,linestyle='dashed',color='orange', label='Entropy (No mental dis.) (AUC = %0.2f)' % roc_auc_4)
    
    fpr_5, tpr_5, thresholds_5 = roc_curve(real_changes_global, js_global)
    roc_auc_5 = auc(fpr_5, tpr_5)
    plt.plot(fpr_5, tpr_5, lw=2, color='blue',label='JS Divergence (Global) (AUC = %0.2f)' % roc_auc_5)
    
    fpr_6, tpr_6, thresholds_6 = roc_curve(real_changes_global, ent_global)
    roc_auc_6 = auc(fpr_6, tpr_6)
    plt.plot(fpr_6, tpr_6, lw=2,linestyle='dashed',color='blue', label='Entropy (Global) (AUC = %0.2f)' % roc_auc_6)
    
    # Plot reference line
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')

  
    if save_fig:
        plt.savefig(setup_paths.PLOTS_EVOLUTION + os.sep+save_name+'.png', format='png', dpi=300)
        
    plt.show()


# Dataset configuration
question = 'emotions_valence_pred'
previous = 31
name_std = 'daily_summary_eb2_standardized_imputedDates_pyectoJosu'
name_imputed = name_std + '_imp_normalizedprobs_log_fechasseguidas'
path_dataset = (
    module_path
    + "/data/sequences_posteriors/posterior_log_dates_"
    + str(previous)
    + "prev_"
    + name_imputed
    + "_"
    + question
    + "_PaddedValences.csv"
)

df_post = pd.read_csv(path_dataset)
df_post['date'] = pd.to_datetime(df_post['date'])
df_post = df_post.sort_values(['id_group', 'date'])

selected_ids = df_post['id'].unique()
df_filtered = df_post[df_post['id'].isin(selected_ids)]

seq_len = 31
split = 1
batch_size = 1
sequence_length = 50
enc_len = 30

input_dim = 7
output_dim = 7
d_model = 64
nhead = 8
num_layers = 2
dim_feedforward = 256
dropout = 0.4
num_epochs = 10
max_seq_len = 50

model_state_dict = torch.load(
    module_path + '/Transformer_timeseries/models/state_dic_model30+20_50prev_2layer_nnl_evalTrue.pt'
)
trans_model = transformers.Transformer_model3(
    input_dim, output_dim, max_seq_len, d_model, nhead, num_layers, dim_feedforward, dropout
)
trans_model.load_state_dict(model_state_dict)

model_path = module_path + 'classification/models/xgb_model_31_7prev_1aheadd.pkl'
mlp_clf = joblib.load(model_path)

output_folder = module_path + 'classification_eval/results/change_det_entropy_div'
os.makedirs(output_folder, exist_ok=True)

results = []
for idx, sel_id in enumerate(df_filtered['id'].unique()):
    print(f"Processing id: {sel_id}")

    df_id = df_post[df_post['id'] == sel_id]
    groups_train, groups_val = dataloaders.Create_train_val_groups_fromdf(df_id, seq_len, split)
    dataset_train, dataloader_train_sub, dataset_val, dataloader_val_sub = (
        dataloaders.create_dataloaders_TestMetrics_paddingDec(
            groups_train, groups_val, batch_size, sequence_length, enc_len,
            include_labels=True, shuffle=False,
        )
    )

    X_train, y_train = metrics_plots.get_dataset_from_transformer_selectinglastDay(
        dataloader_train_sub, trans_model, max_seq_len, d_model, day=0
    )
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1] * X_train.shape[2]))
    n_days_class = 7
    variables = n_days_class * 7
    X_train = X_train[:, -variables:]

    y_train_diff = np.abs(np.diff(y_train))
    y_train_diff = np.where(np.logical_or(y_train_diff == 1, y_train_diff == 2), 1, y_train_diff)
    y_train_diff = np.array(y_train_diff)

    probabilities_series = mlp_clf.predict_proba(X_train)
    window_size = 3
    js_distances = [
        calculate_js_distance(
            probabilities_series[max(0, i - window_size):i, :].mean(axis=0),
            probabilities_series[i, :],
        )
        for i in range(1, len(probabilities_series))
    ]
    entropies = calculate_average_entropy(probabilities_series, window_size=window_size)

    results.append({
        'id': sel_id,
        'entropy': entropies.tolist(),
        'js_divergence': js_distances,
    })

    if idx % 100 == 0:
        print(f"Saving plot for ID {sel_id} (index {idx})")
        fig_name = f'entropy_div_id{sel_id}.png'
        fig_path = os.path.join(output_folder, fig_name)
        plot_sequence_evol_both(
            js_distances,
            entropies,
            y_train_diff,
            'JS_divergence',
            'Entropy',
            save_path=fig_path,
            probs_subplot=False,
            probabilities_series=None,
            save_fig=True,
        )

df_summary = pd.DataFrame(results)
df_summary.to_csv(os.path.join(output_folder, 'entropy_js_divergence_summary.csv'), index=False)
print(f"Done. Figures in '{output_folder}', summary in 'entropy_js_divergence_summary.csv'.")
