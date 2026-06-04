import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import argparse
import os
import sys

# Paths
from classiification.basic_functions import dataloaders, transformers

# Set random seeds for reproducibility

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
hmm_path = setup_paths.hmm_path
class_path = setup_paths.class_path
torch.manual_seed(0)
np.random.seed(0)


# Main function
def main(sel_id):
    name_log = 'daily_train_class_standardized'
    name = f"{name_log}_imp_normalizedprobs_log"
    dataset = pd.read_csv(module_path + '/data/daily_sum/' + name + '.csv')

    days_window = 30
    df = dataset[dataset['id'] == sel_id]
    df['date'] = pd.to_datetime(df['date'], format='%y-%m-%d')
    df = df.sort_values('date').reset_index(drop=True)
    df['id_group'] = [f'{sel_id}_{i // days_window:02d}' for i in range(len(df))]
    df['date_real'] = df['date']

    ultimo_grupo = df['id_group'].iloc[-1]
    filas_en_ultimo_grupo = df[df['id_group'] == ultimo_grupo].shape[0]
    if filas_en_ultimo_grupo < days_window:
        filas_faltantes = days_window - filas_en_ultimo_grupo
        filas_extra = pd.DataFrame({
            'id': [df['id'].iloc[-1]] * filas_faltantes,
            'date': [pd.NaT] * filas_faltantes,
            'id_group': [ultimo_grupo] * filas_faltantes,
            'p(s_0|x_t)': [1/7] * filas_faltantes,
            'p(s_1|x_t)': [1/7] * filas_faltantes,
            'p(s_2|x_t)': [1/7] * filas_faltantes,
            'p(s_3|x_t)': [1/7] * filas_faltantes,
            'p(s_4|x_t)': [1/7] * filas_faltantes,
            'p(s_5|x_t)': [1/7] * filas_faltantes,
            'p(s_6|x_t)': [1/7] * filas_faltantes,
            'emotions_valence_pred': [np.nan] * filas_faltantes,
            'date_real': [pd.NaT] * filas_faltantes
        })
        df = pd.concat([df, filas_extra], ignore_index=True)

    df['date'] = df.groupby('id_group').cumcount()
    columnas_seleccionadas = [
        'id', 'date_real', 'date', 'id_group',
        'p(s_0|x_t)', 'p(s_1|x_t)', 'p(s_2|x_t)', 'p(s_3|x_t)',
        'p(s_4|x_t)', 'p(s_5|x_t)', 'p(s_6|x_t)', 'emotions_valence_pred'
    ]
    df_final = df[columnas_seleccionadas]
    df_final = df_final.rename(columns={'id': 'user', 'date': 'date_time', 'emotions_valence_pred': 'valence'})
    df_final['user'] = df_final['user'].astype('float64')
    
    output_path = f'{module_path}/data/windowed_sequences/widowed_{days_window}_pat{sel_id}.csv'
    df_final.to_csv(output_path, index=False)

    # Load transformer model and dataloader
    trans_name = 'state_dic_model30+20_50prev_2layer_nnl_evalTrue.pt'
    model_state_dict = torch.load(module_path + '/Transformer_timeseries/models/' + trans_name)
    model = transformers.Transformer_model3(input_dim=7, output_dim=7, max_seq_len=50, d_model=64, nhead=8, 
                                            num_layers=2, dim_feedforward=256, dropout=0.4)
    model.load_state_dict(model_state_dict)
    print('Transformer model loaded')

    groups_train, groups_val = dataloaders.Create_train_val_groups(output_path, seq_len=30, split=1)
    _, dataloader_train, _, _ = dataloaders.create_dataloaders_TestMetrics_paddingDec_ids(
        groups_train, groups_val, batch_size=1, sequence_length=50, enc_len=30, include_labels=True, shuffle=False
    )

    # Collect embeddings
    all_embeddings = []
    for enc_input, _, _, _, id_batch, id_group_batch in dataloader_train:
        embeddings = get_encoder_embeddings(model, enc_input, max_seq_len=50, d_model=64, 
                                            id_batch=id_batch, id_group_batch=id_group_batch)
        all_embeddings.extend(embeddings)

    # Save embeddings
    embedding_arrays = [emb['embeddings'] for emb in all_embeddings]
    all_embeddings_tensor = torch.tensor(np.concatenate(embedding_arrays, axis=0))
    df_embeddings = pd.DataFrame(all_embeddings_tensor.numpy())
    df_embeddings['id'] = df_final['user'].values
    df_embeddings['date_real'] = df_final['date_real'].values
    df_embeddings = df_embeddings.dropna(subset=['date_real']).reset_index(drop=True)
    df_embeddings = df_embeddings[['id', 'date_real'] + [col for col in df_embeddings.columns if col not in ['id', 'date_real']]]
    df_embeddings.to_csv(f'{module_path}/data/embeddings/embeddings_id{sel_id}.csv', index=False)
    print("Embeddings saved.")

def get_encoder_embeddings(model, enc_input, max_seq_len, d_model, id_batch, id_group_batch):
    embeddings = []
    with torch.no_grad():
        x = model.input_embedding(enc_input.to(model.input_embedding.weight.dtype))
        pos_embed = transformers.positional_encoding(max_seq_len, d_model, batch_size=enc_input.size(0))
        x += pos_embed[:, :enc_input.size(1), :]
        encoder_output = model.encoder(x.transpose(0, 1)).transpose(0, 1)
        for i in range(enc_input.size(0)):
            embeddings.append({'embeddings': encoder_output[i].cpu().numpy(), 'id': id_batch[i], 'id_group': id_group_batch[i]})
    return embeddings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run script with specified sel_id")
    parser.add_argument("sel_id", type=int, help="ID of the user to process")
    args = parser.parse_args()
    main(args.sel_id)
