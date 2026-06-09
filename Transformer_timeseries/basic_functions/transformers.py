import os

import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot
from Transformer_timeseries.basic_functions import metrics_plots
import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")

from torch.utils.data import DataLoader

def positional_encoding(seq_len,hidden_size,batch_size):
        # Create empty positional encoding matrix
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2) * -(math.log(10000.0) / hidden_size))
        pe = torch.zeros(seq_len, hidden_size)
        
        # Compute the positional encoding
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0).repeat(batch_size,1,1)


import torch
import torch.nn as nn

class Transformer_model3(nn.Module):
    def __init__(self, input_dim, output_dim,max_seq_len, d_model=64, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.05,logprob=False,prob=False):
        super().__init__()
        self.output_dim = output_dim

        
        # Encoder
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers
        )
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.input_embedding_dec = nn.Linear(input_dim, d_model)
        
        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers
        )
        self.output_embedding = nn.Linear(d_model, output_dim)
        self.logsoftmax = nn.LogSoftmax(dim=2) 
        self.softmax=nn.Softmax(dim=2)

        self.logprob=logprob
        self.prob=prob
        
    def positional_encoding(seq_len,hidden_size,batch_size):
        # Create empty positional encoding matrix
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2) * -(math.log(10000.0) / hidden_size))
        pe = torch.zeros(seq_len, hidden_size)
        
        # Compute the positional encoding
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0).repeat(batch_size,1,1)
  
        
    def forward(self, enc_input,dec_input,max_seq_len,d_model,src_mask=None,tgt_mask=None):
        # Input shape: (batch_size, input_seq_len, input_dim)
        batch_size, input_seq_len, input_dim = enc_input.size()
        batch_size, output_seq_len, input_dim = dec_input.size()
        
        x=enc_input

        # Embed input
        x = x.to(self.input_embedding.weight.dtype) ##
       
        x = self.input_embedding(x)
        
        # Add positional encoding
        
        pos_embed = positional_encoding(max_seq_len, d_model, batch_size).to(
            device=x.device, dtype=x.dtype
        )

        pos_embed_enc=pos_embed[:,:input_seq_len,:]
        x = x + pos_embed_enc
      
        
        # Transpose input for encoder
        x = x.transpose(0, 1)


        if src_mask is not None:
            x = self.encoder(x, src_mask=src_mask)
        else:
            x = self.encoder(x)
        

        # Initialize decoder input with last element of encoder output
        
        dec_input=dec_input.to(self.input_embedding.weight.dtype)
        
        decoder_input = self.input_embedding(dec_input)

        pos_embed_dec=pos_embed[:,input_seq_len:,:]
        decoder_input = decoder_input + pos_embed_dec # add from all batches the last positional encoding
      

        # Transpose decoder input for decoder
        decoder_input = decoder_input.transpose(0, 1)
        

        # Make src mask for decoder with size
        
        # tgt_mask = torch.triu(torch.ones(output_sequence_length, output_sequence_length), diagonal=1).bool()
        #tgt_mask = torch.tril(torch.ones(output_seq_len, output_seq_len), diagonal=-1).bool()
        # print(tgt_mask)

        # with torch.no_grad():
        tgt_mask = torch.triu(torch.ones((output_seq_len,output_seq_len))* float('-inf'), diagonal=1)
       
        # tgt_mask= torch.tril(torch.ones((output_seq_len,output_seq_len), dtype=torch.bool), diagonal=1)
        #torch.triu(torch.ones(mask_shape)* float('-inf'), diagonal=1)
        # Decoder
        if tgt_mask is not None:
            # print('mask for decoder: ',tgt_mask)
            output = self.decoder(tgt=decoder_input, memory=x, tgt_mask=tgt_mask)
            
        else:
            output = self.decoder(tgt=decoder_input, memory=x)

        
        # Transpose output back to (batch_size, output_seq_len, output_dim)
        output = output.transpose(0, 1)
        #print('output trans: ', output.shape)
        
        # Project output to output_dim
        output = self.output_embedding(output)

        if self.logprob:

          output = self.logsoftmax(output)
        
        if self.prob:

          output = self.softmax(output)
        
       
        
        return output


import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")


import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def jensen_divergence(p, q):
    """
    Computes the Jensen-Shannon divergence between probability distributions p and q
    """
    m = 0.5 * (p + q)
    return 0.5 * (torch.nn.functional.kl_div(p, m) + torch.nn.functional.kl_div(q, m))


def transformer_model_divergence(model,epochs,lr,max_seq_len,d_model,dataloader_train_sub,dataloader_val_sub,logprob=False,prob=False):


  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  # Define the KLDivLoss function
  kl_loss_fn = torch.nn.KLDivLoss(reduction='batchmean')


  # Train model
  train_loss=[]
  epoch_val_loss=[]

  train_loss_std=[]
  val_loss_std=[]

  js_div_train=[]
  js_div_val=[]
  js_div_std_train=[]
  js_div_std_val=[]


  for epoch in range(0,epochs):
      running_loss = 0.0
      train_div=0.0
      train_l_std=0.0
      train_div_std=0.0

      for  i, data in enumerate(dataloader_train_sub):
        
          en_input=data[0]
          dec_input=data[1]
          targets_orig=data[2]
      
          # targets = torch.unsqueeze(targets, 1)
          targets=torch.exp(targets_orig)
          targets_orig=targets_orig.type(torch.float32)
          targets = targets.type(torch.float32)

          # Zero gradients
          optimizer.zero_grad()
          
          # Forward pass
          
          outputs = model(en_input,dec_input,max_seq_len,d_model,logprob=logprob,prob=prob)
      
          # Compute loss
        
          #loss=jensen_divergence(outputs, targets)
          # Compute the KL divergence loss
          loss = kl_loss_fn(outputs, targets)


          targets_num=targets.detach().numpy()
          output_num=outputs.detach().numpy()
          output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_num)

          js_div=metrics_plots.js_divergence(output_softmax,targets_num)
          train_div+=np.mean(js_div)
          train_div_std += np.std(js_div)
          
          
          # Backward pass and optimization step

          loss.backward()
          optimizer.step()
          # Update running loss
          running_loss += loss.item()


          train_l_std +=torch.std(loss)

        # evaluate on validation set
      with torch.no_grad():
          # prepare validation data
          #val_file_paths = ['val_series1.txt', 'val_series2.txt', 'val_series3.txt']
          
          val_loss = 0.0
          val_div= 0.0
          val_l_std=0.0
          val_div_std=0.0

          model.eval() #evaluate model 

          for i, data  in enumerate(dataloader_val_sub):

              val_inputs=data[0]
              val_dec_input=data[1]
              val_targets_orig=data[2]
              
              
              # val_targets = torch.unsqueeze(val_targets, 1)
              val_targets=torch.exp(val_targets_orig)
              val_targets = val_targets.type(torch.float32)
              val_targets_orig = val_targets_orig.type(torch.float32)

              val_outputs = model(val_inputs,val_dec_input,max_seq_len,d_model,logprob=logprob,prob=prob)
              # v_loss= js_divergence(val_outputs, val_targets)
              v_loss = kl_loss_fn(val_outputs, val_targets)
              val_loss += v_loss.item()
              val_l_std +=torch.std(v_loss)

              val_targets_num=val_targets.detach().numpy()
              val_output_num=val_outputs.detach().numpy()
              val_output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, val_output_num)

              div_val=metrics_plots.js_divergence(val_output_softmax,val_targets_num)
              val_div+=np.mean(div_val)
              val_div_std+=np.std(div_val)

          model.train()

      epoch_val_loss.append(val_loss / len(dataloader_val_sub))
      epoch_loss = running_loss / len(dataloader_train_sub)
      train_loss.append(epoch_loss)

      train_loss_std.append(train_l_std/len(dataloader_train_sub))
      val_loss_std.append(val_l_std/len(dataloader_train_sub))

      js_div_train.append(train_div / len(dataloader_train_sub))
      js_div_val.append(val_div / len(dataloader_val_sub))
      js_div_std_train.append(train_div_std / len(dataloader_train_sub))
      js_div_std_val.append(val_div_std / len(dataloader_val_sub))


      if epoch %5==0:

        # Print epoch loss
        
        print('Epoch {}: train loss = {}'.format(epoch+1, epoch_loss))
        print('Epoch {}: validation loss = {}'.format(epoch+1, epoch_val_loss[-1]))

        print('JS divergence Train = {} - Validation {}'.format(js_div_train[-1],js_div_val[-1]))

  return model,train_loss,train_loss_std,epoch_val_loss,val_loss_std,js_div_train,js_div_std_train,js_div_val,js_div_std_val
      


import torch
import torch.nn as nn
import math

# Embedding para características continuas con manejo de valores faltantes
class ContinuousEmbedding(nn.Module):
    def __init__(self, input_dim, embed_dim):
        super().__init__()
        self.present_embedding = nn.Embedding(2, embed_dim)  # Embedding para "presente" (1) y "faltante" (0)
        self.bias = nn.Parameter(torch.zeros(embed_dim))  # Sesgo
        self.scale = nn.Linear(input_dim, embed_dim, bias=False)  # Escalado para valores presentes

    def forward(self, x, mask):
        """
        x: Tensor de características continuas, de tamaño (batch_size, seq_len, input_dim).
        mask: Tensor binario indicando presencia (1) o ausencia (0), de tamaño (batch_size, seq_len).
        """
        present_embed = self.present_embedding(mask.long())  # Obtener embeddings para "presente" y "faltante"
        scaled_values = mask.unsqueeze(-1) * self.scale(x)  # Escalar valores presentes
        embed = present_embed + scaled_values + self.bias  # Combinar
        return embed


# Embedding para características categóricas con manejo de valores faltantes
class CategoricalEmbedding(nn.Module):
    def __init__(self, num_categories, embed_dim):
        super().__init__()
        self.category_embedding = nn.Embedding(num_categories + 1, embed_dim, padding_idx=num_categories)  # Padding para valores faltantes
        self.missing_embedding = nn.Embedding(2, embed_dim)  # Embedding para máscara (0: faltante, 1: presente)

    def forward(self, x, mask):
        """
        x: Tensor de características categóricas, de tamaño (batch_size, seq_len).
        mask: Tensor binario indicando presencia (1) o ausencia (0), de tamaño (batch_size, seq_len).
        """
        category_embed = self.category_embedding(x)  # Embedding categórico
        missing_embed = self.missing_embedding(mask.long())  # Embedding basado en la máscara
        embed = category_embed + missing_embed  # Combinar ambos
        return embed


# Modelo Transformer con manejo de valores faltantes
class TransformerModelWithMask(nn.Module):
    def __init__(self, input_dim_cont, input_dim_cat, num_categories, output_dim, max_seq_len, d_model=64, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Embeddings
        self.continuous_embedding = ContinuousEmbedding(input_dim_cont, d_model)
        self.categorical_embedding = CategoricalEmbedding(num_categories, d_model)
        
        # Positional encoding
        self.positional_encoding = self.create_positional_encoding(max_seq_len, d_model)
        
        # Encoder
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers
        )

        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers
        )

        # Output layer
        self.output_layer = nn.Linear(d_model, output_dim)

    def create_positional_encoding(self, seq_len, d_model):
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # Agregar dimensión batch

    def forward(self, enc_cont, enc_cat, enc_mask_cont, enc_mask_cat, dec_cont, dec_cat, dec_mask_cont, dec_mask_cat, target_mask):
        """
        enc_cont: Características continuas del encoder (batch_size, seq_len, input_dim_cont).
        enc_cat: Características categóricas del encoder (batch_size, seq_len).
        enc_mask_cont: Máscara para continuas del encoder (batch_size, seq_len).
        enc_mask_cat: Máscara para categóricas del encoder (batch_size, seq_len).
        dec_cont: Características continuas del decoder (batch_size, seq_len, input_dim_cont).
        dec_cat: Características categóricas del decoder (batch_size, seq_len).
        dec_mask_cont: Máscara para continuas del decoder (batch_size, seq_len).
        dec_mask_cat: Máscara para categóricas del decoder (batch_size, seq_len).
        target_mask: Máscara de atención para el decoder (seq_len, seq_len).
        """
        batch_size, seq_len, _ = enc_cont.size()

        # Continuous and categorical embeddings for encoder
        enc_cont_embed = self.continuous_embedding(enc_cont, enc_mask_cont)
        enc_cat_embed = self.categorical_embedding(enc_cat, enc_mask_cat)
        enc_embed = enc_cont_embed + enc_cat_embed + self.positional_encoding[:, :seq_len, :]

        # Continuous and categorical embeddings for decoder
        dec_cont_embed = self.continuous_embedding(dec_cont, dec_mask_cont)
        dec_cat_embed = self.categorical_embedding(dec_cat, dec_mask_cat)
        dec_embed = dec_cont_embed + dec_cat_embed + self.positional_encoding[:, :seq_len, :]

        # Pass through encoder and decoder
        enc_output = self.encoder(enc_embed.transpose(0, 1))  # Transpose para ajustar a PyTorch
        dec_output = self.decoder(dec_embed.transpose(0, 1), enc_output, tgt_mask=target_mask)

        # Output projection
        output = self.output_layer(dec_output.transpose(0, 1))  # Volver a batch_first
        return output


## TRAINING FUNCTION 
def train_model(model,epochs,lr,max_seq_len,d_model,dataloader_train_sub,dataloader_val_sub,loss_type='MSE',tgt_exp=True,eval=False):

  if loss_type=='MSE':
    criterion = nn.MSELoss()
  elif loss_type=='cross_entropy':
    criterion = nn.CrossEntropyLoss()

  elif loss_type == 'NLL':
    criterion = nn.NLLLoss()

  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  # Train model
  train_loss=[]
  epoch_val_loss=[]

  train_loss_std=[]
  val_loss_std=[]

  js_div_train=[]
  js_div_val=[]
  js_div_std_train=[]
  js_div_std_val=[]


  for epoch in range(0,epochs):
      running_loss = 0.0
      train_div=0.0
      train_l_std=0.0
      train_div_std=0.0

      if eval:
        model.train()

      for  i, data in enumerate(dataloader_train_sub):
        
          en_input=data[0]
          dec_input=data[1]
          targets=data[2]
        
      
          # targets = torch.unsqueeze(targets, 1)
          if tgt_exp:
            targets=torch.exp(targets)
          targets = targets.type(torch.float32)

          # Zero gradients
          optimizer.zero_grad()
          
          # Forward pass
          
          outputs = model(en_input,dec_input,max_seq_len,d_model)
          #print(outputs.shape)
          #print('target: ',targets[0,:,:])
          #print('outputs: ',outputs[0,:,:])
      
          # Compute loss
          loss = criterion(outputs, targets)

          targets_num=targets.detach().numpy()
          output_num=outputs.detach().numpy()
          output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_num)

          js_div=metrics_plots.js_divergence(output_softmax,targets_num)
          train_div+=np.mean(js_div)
          train_div_std += np.std(js_div)
          
          
          # Backward pass and optimization step

          loss.backward()
          optimizer.step()
          # Update running loss
          running_loss += loss.item()
          train_l_std +=torch.std(loss)

        # evaluate on validation set
      if eval:
        model.eval()

      with torch.no_grad():
          # prepare validation data
          #val_file_paths = ['val_series1.txt', 'val_series2.txt', 'val_series3.txt']
          
          val_loss = 0.0
          val_div= 0.0
          val_l_std=0.0
          val_div_std=0.0

          #model.eval() #evaluate model 

          for i, data  in enumerate(dataloader_val_sub):

              val_inputs=data[0]
              val_dec_input=data[1]
              val_targets=data[2]
              
              
              # val_targets = torch.unsqueeze(val_targets, 1)
              if tgt_exp:
                val_targets=torch.exp(val_targets)
              val_targets = val_targets.type(torch.float32)

              val_outputs = model(val_inputs,val_dec_input,max_seq_len,d_model)
              v_loss= criterion(val_outputs, val_targets)
              val_loss += v_loss.item()
              val_l_std +=torch.std(v_loss)

              val_targets_num=val_targets.detach().numpy()
              val_output_num=val_outputs.detach().numpy()
              val_output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, val_output_num)

              div_val=metrics_plots.js_divergence(val_output_softmax,val_targets_num)
              val_div+=np.mean(div_val)
              val_div_std+=np.std(div_val)

          #model.train()

      epoch_val_loss.append(val_loss / len(dataloader_val_sub))
      epoch_loss = running_loss / len(dataloader_train_sub)
      train_loss.append(epoch_loss)

      train_loss_std.append(train_l_std/len(dataloader_train_sub))
      val_loss_std.append(val_l_std/len(dataloader_train_sub))

      js_div_train.append(train_div / len(dataloader_train_sub))
      js_div_val.append(val_div / len(dataloader_val_sub))
      js_div_std_train.append(train_div_std / len(dataloader_train_sub))
      js_div_std_val.append(val_div_std / len(dataloader_val_sub))


      if epoch %5==0:

        # Print epoch loss
        
        print('Epoch {}: train loss = {}'.format(epoch, epoch_loss))
        print('Epoch {}: validation loss = {}'.format(epoch, epoch_val_loss[-1]))
        print('JS divergence Train = {} - Validation {}'.format(js_div_train[-1],js_div_val[-1]))

  return model,train_loss,train_loss_std,epoch_val_loss,val_loss_std,js_div_train,js_div_std_train,js_div_val,js_div_std_val
      

 ## TRAINING FUNCTION 
def train_model_NNL(model,epochs,lr,max_seq_len,d_model,dataloader_train_sub,dataloader_val_sub,eval=False):

 
  criterion = nn.NLLLoss()

  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  # Train model
  train_loss=[]
  epoch_val_loss=[]

  train_loss_std=[]
  val_loss_std=[]

  js_div_train=[]
  js_div_val=[]
  js_div_std_train=[]
  js_div_std_val=[]


  for epoch in range(0,epochs):
      running_loss = 0.0
      train_div=0.0
      train_l_std=0.0
      train_div_std=0.0

      if eval:
        model.train()

      for  i, data in enumerate(dataloader_train_sub):
        
          en_input=data[0]
          dec_input=data[1]
          targets=data[2]
        
          
          max_class_indices = torch.argmax(targets, dim=2)
          max_targets = max_class_indices.type(torch.float32)

          # Zero gradients
          optimizer.zero_grad()
          
          # Forward pass
          outputs = model(en_input,dec_input,max_seq_len,d_model)
          target_conc  = max_targets.view(-1) 
          output_conc = outputs.view(-1, outputs.shape[-1])
          #print(outputs.shape)
      
          # Compute loss
          target_conc = target_conc.to(torch.long)
          loss = criterion(output_conc, target_conc)


          targets_num=targets.detach().numpy()
          output_num=outputs.detach().numpy()
          output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_num)

          js_div=metrics_plots.js_divergence(output_softmax,targets_num)
          train_div+=np.mean(js_div)
          train_div_std += np.std(js_div)
          
          
          # Backward pass and optimization step

          loss.backward()
          optimizer.step()
          # Update running loss
          running_loss += loss.item()
          train_l_std +=torch.std(loss)

        # evaluate on validation set
      if eval:
        model.eval()

      with torch.no_grad():
          # prepare validation data
          #val_file_paths = ['val_series1.txt', 'val_series2.txt', 'val_series3.txt']
          
          val_loss = 0.0
          val_div= 0.0
          val_l_std=0.0
          val_div_std=0.0

          #model.eval() #evaluate model 

          for i, data  in enumerate(dataloader_val_sub):

              val_inputs=data[0]
              val_dec_input=data[1]
              val_targets=data[2]
            
              val_max_targets = torch.argmax(val_targets, dim=2)
              val_max_targets = val_max_targets.type(torch.float32)

              val_outputs = model(val_inputs,val_dec_input,max_seq_len,d_model)
              val_target_conc  = val_max_targets.view(-1) 
              val_output_conc = val_outputs.view(-1, val_outputs.shape[-1])

              val_target_conc = val_target_conc.to(torch.long)
              v_loss= criterion(val_output_conc, val_target_conc)
              val_loss += v_loss.item()
              val_l_std +=torch.std(v_loss)

              val_targets_num=val_targets.detach().numpy()
              val_output_num=val_outputs.detach().numpy()
              val_output_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, val_output_num)

              div_val=metrics_plots.js_divergence(val_output_softmax,val_targets_num)
              val_div+=np.mean(div_val)
              val_div_std+=np.std(div_val)

          #model.train()

      epoch_val_loss.append(val_loss / len(dataloader_val_sub))
      epoch_loss = running_loss / len(dataloader_train_sub)
      train_loss.append(epoch_loss)

      train_loss_std.append(train_l_std/len(dataloader_train_sub))
      val_loss_std.append(val_l_std/len(dataloader_train_sub))

      js_div_train.append(train_div / len(dataloader_train_sub))
      js_div_val.append(val_div / len(dataloader_val_sub))
      js_div_std_train.append(train_div_std / len(dataloader_train_sub))
      js_div_std_val.append(val_div_std / len(dataloader_val_sub))


      if epoch %5==0:

        # Print epoch loss
        
        print('Epoch {}: train loss = {}'.format(epoch, epoch_loss))
        print('Epoch {}: validation loss = {}'.format(epoch, epoch_val_loss[-1]))
        print('JS divergence Train = {} - Validation {}'.format(js_div_train[-1],js_div_val[-1]))

  return model,train_loss,train_loss_std,epoch_val_loss,val_loss_std,js_div_train,js_div_std_train,js_div_val,js_div_std_val
           
           
           
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import os
import numpy as np

def train_model_RealData(model, epochs, lr, max_seq_len, d_model, dataloader_train_sub, dataloader_val_sub, eval=False, patience=5, checkpoint_dir='checkpoints/'):
    criterion = nn.MSELoss(reduction='none')  # Use MSE loss with no reduction to calculate per-element loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Initialize tracking variables for early stopping
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    # Prepare checkpoint directory
    if checkpoint_dir is not None:
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
  
    train_loss = []
    epoch_val_loss = []

    for epoch in range(epochs):
        running_loss = 0.0

        #if eval:
        model.train()

        for i, data in enumerate(dataloader_train_sub):
            en_input, dec_input, targets, decoder_mask, target_mask = data
            en_input = en_input.float()  # Explicitly cast to float32
            dec_input = dec_input.float()  # Explicitly cast to float32
            targets = targets.float()

            # Forward pass through the model
            outputs = model(en_input, dec_input, max_seq_len, d_model)

            # Flatten the outputs and targets to 1D vectors for MSE loss calculation
            outputs_flat = outputs.view(-1, outputs.shape[-1])  # (batch_size * seq_len * features, output_dim)
            targets_flat = targets.view(-1, targets.shape[-1])  # Same shape for targets

            # Flatten the masks (to the same length as outputs and targets)
            target_mask_flat = target_mask.view(-1, target_mask.shape[-1]) 
            target_mask_flat = torch.isfinite(target_mask_flat).float()

            # Mask out the values where the mask is 0 (missing data)
            mask = target_mask_flat  # Only valid values where both masks are 1

            # Calculate MSE loss for each element, but exclude those where the mask is 0
            loss = criterion(outputs_flat, targets_flat)  # Calculate per-element MSE loss
            loss = loss * mask  # Apply mask to ignore missing values

            # Average loss over valid (non-missing) values
            valid_loss = loss.sum() / mask.sum()  # Sum the loss and normalize by the number of valid (non-missing) points

            # Backward pass and optimization step
            optimizer.zero_grad()
            valid_loss.backward()
            optimizer.step()

            running_loss += valid_loss.item()

        # Evaluate on validation set
        #if eval:
        model.eval()

        with torch.no_grad():
            val_loss = 0.0
            for i, data in enumerate(dataloader_val_sub):
                val_en_input, val_dec_input, val_targets, val_decoder_mask, val_target_mask = data

                # Forward pass through the model
                val_outputs = model(val_en_input, val_dec_input, max_seq_len, d_model)

                # Flatten the validation outputs and targets
                val_outputs_flat = val_outputs.view(-1, val_outputs.shape[-1])
                val_targets_flat = val_targets.view(-1, val_targets.shape[-1])

                # Flatten the validation masks
          
                val_target_mask_flat = val_target_mask.view(-1, val_target_mask.shape[-1]) 
                val_target_mask_flat = torch.isfinite(val_target_mask_flat).float()

                # Mask out the values where the mask is 0 (missing data)
                val_mask = val_target_mask_flat

                # Calculate MSE loss for each element, but exclude those where the mask is 0
                val_loss_per_element = criterion(val_outputs_flat, val_targets_flat)
                val_loss_per_element = val_loss_per_element * val_mask  # Apply mask to ignore missing values

                # Average loss over valid (non-missing) values
                val_valid_loss = val_loss_per_element.sum() / val_mask.sum()

                val_loss += val_valid_loss.item()

        # Track losses
        epoch_val_loss.append(val_loss / len(dataloader_val_sub))
        epoch_loss = running_loss / len(dataloader_train_sub)
        train_loss.append(epoch_loss)

        # Print loss every few epochs
        if epoch % 5 == 0:
            print(f'Epoch {epoch}: train loss = {epoch_loss:.4f}')
            print(f'Epoch {epoch}: validation loss = {epoch_val_loss[-1]:.4f}')

        # Early stopping check
        if epoch_val_loss[-1] < best_val_loss:
            best_val_loss = epoch_val_loss[-1]
            epochs_without_improvement = 0
            # Save checkpoint if validation loss improved
            if checkpoint_dir:
              checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}_val_loss_{best_val_loss:.4f}.pth')
              torch.save(model.state_dict(), checkpoint_path)
              print(f"Model checkpoint saved at {checkpoint_path}")
              
         
        else:
            epochs_without_improvement += 1

        # Stop early if no improvement in validation loss for 'patience' epochs
        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    return model, train_loss, epoch_val_loss


def _device_label(device: torch.device) -> str:
    if device.type != 'cuda':
        return 'cpu'
    idx = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')
    return f'cuda:{idx} ({name}) [CUDA_VISIBLE_DEVICES={visible}]'


def _training_device():
    """Pick CUDA when available and USE_CUDA=1, else CPU."""
    if os.environ.get('USE_CUDA', '1') == '0':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def train_model_HiddenStates(
    model,
    epochs,
    lr,
    max_seq_len,
    d_model,
    dataloader_train_sub,
    dataloader_val_sub,
    eval=False,
    patience=5,
    checkpoint_dir='checkpoints/',
    log_training=False,
    log_dir=None,
    experiment_name='transformer',
):
    device = _training_device()
    model = model.to(device)
    if os.environ.get('USE_MULTI_GPU', '0') == '1' and device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f'Training with DataParallel on {torch.cuda.device_count()} GPUs ({_device_label(device)})')
    else:
        print(f'Training on {_device_label(device)}')

    criterion = nn.MSELoss(reduction='none')  # Use MSE loss with no reduction to calculate per-element loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Initialize tracking variables for early stopping
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    # Prepare checkpoint directory
    
    # Prepare checkpoint directory
    if checkpoint_dir is not None:
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)
   

    train_loss = []
    epoch_val_loss = []

    tb_writer = None
    if log_training and log_dir is not None:
        from pathlib import Path

        from pipeline.training_log import tensorboard_writer

        tb_writer = tensorboard_writer(Path(log_dir), experiment_name=experiment_name)
        if tb_writer is not None:
            print(f"[train_model_HiddenStates] TensorBoard -> {Path(log_dir) / experiment_name}")

    for epoch in range(epochs):
        running_loss = 0.0

        #if eval:
        model.train()

        for i, data in enumerate(dataloader_train_sub):
            en_input, dec_input, targets, decoder_mask, target_mask = data
            en_input = en_input.float().to(device)
            dec_input = dec_input.float().to(device)
            targets = targets.float().to(device)

            # Forward pass through the model
            outputs = model(en_input, dec_input, max_seq_len, d_model)

            # Flatten the outputs and targets to 1D vectors for MSE loss calculation
            outputs_flat = outputs.view(-1, outputs.shape[-1])  # (batch_size * seq_len * features, output_dim)
            targets_flat = targets.view(-1, targets.shape[-1])  # Same shape for targets

            # Flatten the masks (to the same length as outputs and targets)
            target_mask_flat = target_mask.view(-1, target_mask.shape[-1]) 
            target_mask_flat = torch.isfinite(target_mask_flat).float()

  
            # Calculate MSE loss for each element, but exclude those where the mask is 0
            loss = criterion(outputs_flat, targets_flat)  # Calculate per-element MSE loss
           

            # Average loss over valid (non-missing) values
            valid_loss = loss.mean()   # Sum the loss and normalize by the number of valid (non-missing) points

            # Backward pass and optimization step
            optimizer.zero_grad()
            valid_loss.backward()
            optimizer.step()

            running_loss += valid_loss.item()

        # Evaluate on validation set
        #if eval:
        model.eval()

        with torch.no_grad():
            val_loss = 0.0
            for i, data in enumerate(dataloader_val_sub):
                val_en_input, val_dec_input, val_targets, val_decoder_mask, val_target_mask = data
                val_en_input = val_en_input.float().to(device)
                val_dec_input = val_dec_input.float().to(device)
                val_targets = val_targets.float().to(device)

                # Forward pass through the model
                val_outputs = model(val_en_input, val_dec_input, max_seq_len, d_model)

                # Flatten the validation outputs and targets
                val_outputs_flat = val_outputs.view(-1, val_outputs.shape[-1])
                val_targets_flat = val_targets.view(-1, val_targets.shape[-1])

                # Flatten the validation masks
          
               
                # Calculate MSE loss for each element, but exclude those where the mask is 0
                val_loss_per_element = criterion(val_outputs_flat, val_targets_flat)
              

                # Average loss over valid (non-missing) values
                val_valid_loss = val_loss_per_element.mean() 

                val_loss += val_valid_loss.item()

        # Track losses
        epoch_val_loss.append(val_loss / len(dataloader_val_sub))
        epoch_loss = running_loss / len(dataloader_train_sub)
        train_loss.append(epoch_loss)

        # Print loss every few epochs
        if epoch % 5 == 0:
            print(f'Epoch {epoch}: train loss = {epoch_loss:.4f}')
            print(f'Epoch {epoch}: validation loss = {epoch_val_loss[-1]:.4f}')

        if tb_writer is not None:
            tb_writer.add_scalar('loss/train', epoch_loss, epoch)
            tb_writer.add_scalar('loss/val', epoch_val_loss[-1], epoch)

        # Early stopping check
        if epoch_val_loss[-1] < best_val_loss:
            best_val_loss = epoch_val_loss[-1]
            epochs_without_improvement = 0
            
            # Save checkpoint if validation loss improved
            
            if checkpoint_dir:
              to_save = model.module if isinstance(model, nn.DataParallel) else model
              checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}_val_loss_{best_val_loss:.4f}.pth')
              torch.save(to_save.state_dict(), checkpoint_path)
              print(f"Model checkpoint saved at {checkpoint_path}")
                
    
        else:
            epochs_without_improvement += 1

        # Stop early if no improvement in validation loss for 'patience' epochs
        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    if log_training and log_dir is not None:
        from pathlib import Path

        from pipeline.training_log import plot_transformer_loss, save_transformer_training_csv

        log_path = Path(log_dir)
        save_transformer_training_csv(train_loss, epoch_val_loss, log_path / "train.csv")
        plot_transformer_loss(
            train_loss,
            epoch_val_loss,
            log_path / "loss_plot.png",
            title=experiment_name,
        )
        print(f"[train_model_HiddenStates] training logs -> {log_path}")

    if tb_writer is not None:
        tb_writer.close()

    return model, train_loss, epoch_val_loss
  
  
def evaluate_model(model, dataloader, max_seq_len, d_model, apply_mask=True):
    """
    Evaluate the model on a given dataloader and return predictions and targets, with optional filtering using the target mask.

    Args:
        model (torch.nn.Module): The trained model.
        dataloader (torch.utils.data.DataLoader): The dataloader for validation or test data.
        max_seq_len (int): Maximum sequence length for the model.
        d_model (int): The dimensionality of the model.
        apply_mask (bool): Whether to filter outputs and targets using the target mask.

    Returns:
        tuple: (predictions, targets), both as NumPy arrays. If apply_mask=True, only valid (unmasked) values are returned.
    """
    model.eval()  # Set the model to evaluation mode
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for data in dataloader:
            en_input, dec_input, targets, decoder_mask, target_mask = data
            
            # Ensure inputs and targets are in float32
            en_input = en_input.float()
            dec_input = dec_input.float()
            targets = targets.float()

            # Forward pass through the model
            outputs = model(en_input, dec_input, max_seq_len, d_model)

            if apply_mask:
                # Apply the target mask to filter out invalid values
                target_mask = target_mask.float()  # Convert mask to float
                target_mask_flat = target_mask.view(-1, target_mask.shape[-1])  # Flatten the mask

                # Reshape outputs and targets to match the mask
                outputs_flat = outputs.view(-1, outputs.shape[-1])  # Flatten outputs
                targets_flat = targets.view(-1, targets.shape[-1])  # Flatten targets

                # Filter out invalid/masked values
                filtered_outputs = outputs_flat[target_mask_flat > 0].cpu().numpy()
                filtered_targets = targets_flat[target_mask_flat > 0].cpu().numpy()

                # Append the filtered predictions and targets
                all_predictions.append(filtered_outputs)
                all_targets.append(filtered_targets)
            else:
                # Include all predictions and targets without filtering
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

    # Concatenate the list of predictions and targets into NumPy arrays
    if apply_mask:
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
    else:
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

    return all_predictions, all_targets


def train_model_with_missingEnc(
    model, 
    epochs, 
    lr, 
    max_seq_len, 
    d_model, 
    dataloader_train_sub, 
    dataloader_val_sub, 
    patience=5, 
    checkpoint_dir='checkpoints/'
):
    criterion = nn.MSELoss(reduction='none')  # Pérdida MSE sin reducción
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Variables para early stopping
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    # Crear directorio para checkpoints si no existe
    if checkpoint_dir and not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    train_loss = []
    epoch_val_loss = []

    for epoch in range(epochs):
        running_loss = 0.0
        model.train()  # Modo entrenamiento

        for i, data in enumerate(dataloader_train_sub):
            # Desempaquetar datos del DataLoader
            (en_cont, en_cat, dec_cont, dec_cat, 
             targets, enc_mask_cont, enc_mask_cat, 
             dec_mask_cont, dec_mask_cat, target_mask) = data

            # Asegurar que los datos están en formato correcto
            en_cont, en_cat = en_cont.float(), en_cat.long()
            dec_cont, dec_cat = dec_cont.float(), dec_cat.long()
            targets = targets.float()

            # Forward pass
            outputs = model(
                enc_cont=en_cont, 
                enc_cat=en_cat, 
                enc_mask_cont=enc_mask_cont, 
                enc_mask_cat=enc_mask_cat,
                dec_cont=dec_cont, 
                dec_cat=dec_cat, 
                dec_mask_cont=dec_mask_cont, 
                dec_mask_cat=dec_mask_cat, 
                target_mask=None  # No usar máscara en forward por ahora
            )

            # Flatten outputs y targets
            outputs_flat = outputs.view(-1, outputs.shape[-1])  # (batch_size * seq_len, output_dim)
            targets_flat = targets.view(-1, targets.shape[-1])

            # Máscara para valores válidos en los targets
            target_mask_flat = target_mask.view(-1, target_mask.shape[-1])  # (batch_size * seq_len, num_features)
            target_mask_flat = torch.isfinite(target_mask_flat).float()

            # Cálculo de pérdida por elemento, aplicando máscara
            loss = criterion(outputs_flat, targets_flat)
            loss = loss * target_mask_flat  # Aplicar máscara para ignorar valores faltantes

            # Promedio solo sobre valores válidos
            valid_loss = loss.sum() / target_mask_flat.sum()

            # Backpropagation y optimización
            optimizer.zero_grad()
            valid_loss.backward()
            optimizer.step()

            running_loss += valid_loss.item()

        # Evaluación en conjunto de validación
        model.eval()  # Modo evaluación
        with torch.no_grad():
            val_loss = 0.0
            for i, data in enumerate(dataloader_val_sub):
                (val_en_cont, val_en_cat, val_dec_cont, val_dec_cat, 
                 val_targets, val_enc_mask_cont, val_enc_mask_cat, 
                 val_dec_mask_cont, val_dec_mask_cat, val_target_mask) = data

                # Forward pass
                val_outputs = model(
                    enc_cont=val_en_cont.float(), 
                    enc_cat=val_en_cat.long(), 
                    enc_mask_cont=val_enc_mask_cont, 
                    enc_mask_cat=val_enc_mask_cat,
                    dec_cont=val_dec_cont.float(), 
                    dec_cat=val_dec_cat.long(), 
                    dec_mask_cont=val_dec_mask_cont, 
                    dec_mask_cat=val_dec_mask_cat, 
                    target_mask=None
                )

                # Flatten outputs y targets
                val_outputs_flat = val_outputs.view(-1, val_outputs.shape[-1])
                val_targets_flat = val_targets.view(-1, val_targets.shape[-1])

                # Máscara para valores válidos en los targets
                val_target_mask_flat = val_target_mask.view(-1, val_target_mask.shape[-1])
                val_target_mask_flat = torch.isfinite(val_target_mask_flat).float()

                # Pérdida por elemento en validación
                val_loss_per_element = criterion(val_outputs_flat, val_targets_flat)
                val_loss_per_element = val_loss_per_element * val_target_mask_flat

                # Promedio sobre valores válidos
                val_valid_loss = val_loss_per_element.sum() / val_target_mask_flat.sum()
                val_loss += val_valid_loss.item()

        # Registrar pérdidas
        epoch_train_loss = running_loss / len(dataloader_train_sub)
        epoch_val_loss.append(val_loss / len(dataloader_val_sub))
        train_loss.append(epoch_train_loss)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss[-1]:.4f}")

        # Early stopping
        if epoch_val_loss[-1] < best_val_loss:
            best_val_loss = epoch_val_loss[-1]
            epochs_without_improvement = 0

            # Guardar checkpoint
            if checkpoint_dir:
                checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch+1}_val_loss_{best_val_loss:.4f}.pth')
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Checkpoint guardado: {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    return model, train_loss, epoch_val_loss
