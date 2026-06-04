
import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot
import setup_paths

import sys
from classification.basic_functions import metrics_plots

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
        
        pos_embed = positional_encoding(max_seq_len, d_model,batch_size)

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
           
