
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import time
import math
from matplotlib import pyplot
import setup_paths

import sys
from classification.basic_functions import metrics_plots,classification_func

import warnings
import warnings
import matplotlib.pyplot as plt
import itertools

# Ignore all warnings
warnings.filterwarnings("ignore")


def positional_encoding(seq_len,hidden_size,batch_size):
        # Create empty positional encoding matrix
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2) * -(math.log(10000.0) / hidden_size))
        pe = torch.zeros(seq_len, hidden_size)
        
        # Compute the positional encoding
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0).repeat(batch_size,1,1)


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

def PositionalEncoding(batch_size, d_model, max_len=5000):
        """
        Inputs
            d_model - Hidden dimensionality of the input.
            max_len - Maximum length of a sequence to expect.
        """
      

        # Create matrix of [SeqLen, HiddenDim] representing the positional encoding for max_len inputs
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe=pe.unsqueeze(0).repeat(batch_size,1,1)
        return pe


class Transformer_model4(nn.Module):
    def __init__(self, input_dim, output_dim,max_seq_len, d_model=64, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.05,logprob=False,prob=False):
        super().__init__()
        self.output_dim = output_dim

        
        # Encoder
        '''
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout),
            num_layers
        )
        '''

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,batch_first=True),
            num_layers,
        )


        self.input_embedding = nn.Linear(input_dim, d_model)
        self.input_embedding_dec = nn.Linear(input_dim, d_model)
        
        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout,batch_first=True),
            num_layers
        )
        self.output_embedding = nn.Linear(d_model, output_dim)
        self.logsoftmax = nn.LogSoftmax(dim=2) 
        self.softmax=nn.Softmax(dim=2)

        self.logprob=logprob
        self.prob=prob
        self.attention_maps = 0.
        
    
  
        
    def forward(self, enc_input,dec_input,max_seq_len,d_model,src_mask=None,tgt_mask=None):
        # Input shape: (batch_size, input_seq_len, input_dim)
        batch_size, input_seq_len, input_dim = enc_input.size()
        batch_size, output_seq_len, input_dim = dec_input.size()
        
        x=enc_input

        # Embed input
        #x = x.to(self.input_embedding.weight.dtype) ##
       
        #x = self.input_embedding(x)
        
        # Add positional encoding
        
        #pos_embed = positional_encoding(max_seq_len, d_model,batch_size)
        pos_embed = PositionalEncoding(batch_size=batch_size,d_model=d_model, max_len=max_seq_len)
  
        pos_embed_enc=pos_embed[:,:input_seq_len,:]
        
        x = x + pos_embed_enc
       
        x = x.to(dtype=torch.float32)
       
        # Transpose input for encoder
        #x = x.transpose(0, 1)
    

        if src_mask is not None:
            #x = self.encoder(x, src_mask=src_mask)
            x= self.encoder(x)
        else:
            #x = self.encoder(x)
            x= self.encoder(x)


      
        # Initialize decoder input with last element of encoder output
        
        #dec_input=dec_input.to(self.input_embedding.weight.dtype)
        
        #decoder_input = self.input_embedding(dec_input)

        pos_embed_dec=pos_embed[:,input_seq_len:,:]
        decoder_input = dec_input + pos_embed_dec # add from all batches the last positional encoding
        decoder_input = decoder_input.to(dtype=torch.float32)
      

        # Transpose decoder input for decoder
        #decoder_input = decoder_input.transpose(0, 1)
        

        # Make src mask for decoder with size
        
        # tgt_mask = torch.triu(torch.ones(output_sequence_length, output_sequence_length), diagonal=1).bool()
        #tgt_mask = torch.tril(torch.ones(output_seq_len, output_seq_len), diagonal=-1).bool()
        # print(tgt_mask)

        # with torch.no_grad()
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
        #output = output.transpose(0, 1)
        #print('output trans: ', output.shape)
        
        # Project output to output_dim
        #output = self.output_embedding(output)

        if self.logprob:

          output = self.logsoftmax(output)
        
        if self.prob:

          output = self.softmax(output)
        
  

        return output
        
    def extract_selfattention_maps(transformer_encoder,x):
        attention_maps = []
        num_layers = transformer_encoder.num_layers
        num_heads = transformer_encoder.layers[0].self_attn.num_heads
        norm_first = transformer_encoder.layers[0].norm_first
        with torch.no_grad():
            for i in range(num_layers):
                # compute attention of layer i
                h = x.clone()
                if norm_first:
                    h = transformer_encoder.layers[i].norm1(h)
                attn = transformer_encoder.layers[i].self_attn(h, h, h,need_weights=True)[1]
                print((transformer_encoder.layers[i].self_attn(h, h, h,need_weights=True)).shape)
                attention_maps.append(attn)
                # forward of layer i
                x = transformer_encoder.layers[i](x)
        return attention_maps
    


def extract_selfattention_dec_maps(transformer_decoder,dec_in,memory,tgt_mask):
    attention_maps = []
    num_layers = transformer_decoder.num_layers
    num_heads = transformer_decoder.layers[0].self_attn.num_heads
    norm_first = transformer_decoder.layers[0].norm_first
    
    with torch.no_grad():
        for i in range(num_layers):
            # compute attention of layer i
            h = dec_in.clone()
            mem=memory.clone()
            if norm_first:
                h = transformer_decoder.layers[i].norm1(h)
            attn = transformer_decoder.layers[i].multihead_attn(h, mem, mem,need_weights=True)[1]
            attention_maps.append(attn)
            # forward of layer i
            print()
            x = transformer_decoder.layers[i](dec_in,memory=memory,tgt_mask=tgt_mask)
    return attention_maps
    
          

class TransformerClas_model5(nn.Module):
    def __init__(self, input_dim, output_dim,prev_days,n_days_class, d_model=64, nhead=8, num_layers=3, dim_feedforward=256, dropout_trans=0.05,dropout_class=0.3,logprob=False,prob=False,num_classes=3,complete_enc=False):
        super().__init__()
        self.output_dim = output_dim
        
        # Encoder
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout_trans),
            num_layers
        )
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.input_embedding_dec = nn.Linear(input_dim, d_model)
        
        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout_trans),
            num_layers
        )
        self.output_embedding = nn.Linear(d_model, output_dim)
        self.logsoftmax = nn.LogSoftmax(dim=2) 
        self.softmax=nn.Softmax(dim=2)

        self.logprob=logprob
        self.prob=prob
        self.complete_enc=complete_enc
        d_model_out=n_days_class*7
        self.classification_layer = classification_func.NonLinearNet(d_model_out, num_classes, dropout_class)
        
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
        
        tgt_mask = torch.triu(torch.ones((output_seq_len,output_seq_len))* float('-inf'), diagonal=1)
    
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
        
        # CLASSIFICATION LAYER

        if self.complete_enc:
            enc_prev=enc_input
        else:
            enc_prev=enc_input[:,output.shape[1]-1:,:]

        vector = torch.cat(enc_prev.unbind(dim=1), dim=1)

        # + trans output
        output=torch.tensor(output, dtype=torch.float32)
        vector_trans = torch.cat(output.unbind(dim=1), dim=1)
        conc_enc_out= torch.cat((vector,  vector_trans), dim=1)
        conc_enc_out = torch.tensor(conc_enc_out, dtype=torch.float32)
        


        classification_output = self.classification_layer(conc_enc_out)
       
        
        return classification_output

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
def train_model(model,epochs,lr,max_seq_len,d_model,dataloader_train_sub,dataloader_val_sub,tgt_exp=True,eval=False):

  criterion = nn.MSELoss()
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


# Train model with the classfication targets
def train_model(model,epochs,lr,max_seq_len,d_model,dataloader_train_sub,dataloader_val_sub,tgt_exp=True,eval=False):

  criterion = nn.MSELoss()
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  # Train model
  train_loss=[]
  0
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


def extract_selfattention_maps(transformer_encoder,x):
    attention_maps = []
    num_layers = transformer_encoder.num_layers
    num_heads = transformer_encoder.layers[0].self_attn.num_heads
    norm_first = transformer_encoder.layers[0].norm_first
    with torch.no_grad():
        for i in range(num_layers):
            # compute attention of layer i
            h = x.clone()
            if norm_first:
                h = transformer_encoder.layers[i].norm1(h)
            attn = transformer_encoder.layers[i].self_attn(h, h, h,need_weights=True)[1]
            print(len(transformer_encoder.layers[i].self_attn(h, h, h,need_weights=True)))
            attention_maps.append(attn)
            # forward of layer i
            x = transformer_encoder.layers[i](x)
    return attention_maps

def extract_N_attention_maps(dataloader, n_maps,model,max_seq_len,d_model=64,model_type=3,batch_id = 3 ,add_pos_enc=True,encoder_att=True):
        # n_maps: numberr of attention maps
        # Encoder model
        transformer_encoder = model.encoder
        transformer_encoder = transformer_encoder.double()
        transformer_decoder = model.decoder
        transformer_decoder = transformer_decoder.double()


        att_maps_perbatch=[]
        n=0
        while n<n_maps:
            dataloader_iterator = iter(dataloader)
            if len(next(iter(dataloader)))==3:
                enc_in, dec_in, tgt = next(itertools.islice(dataloader_iterator, batch_id, None))
                #enc_in,dec_in,tgt= next(iter(dataloader))
            elif len(next(iter(dataloader)))==4:
                enc_in, dec_in, tgt,label = next(itertools.islice(dataloader_iterator, batch_id, None))
                #enc_in,dec_in,tgt,label= next(iter(dataloader))
                
            batch_size, input_seq_len, input_dim = enc_in.size()
            batch_size, output_seq_len, input_dim = dec_in.size()

            if model_type==3:
                
                enc_in = enc_in.to(model.input_embedding.weight.dtype) 
                enc_in = model.input_embedding(enc_in)
                if add_pos_enc:
                    pos_embed = positional_encoding(max_seq_len, d_model,batch_size)
                    pos_embed_enc=pos_embed[:,:input_seq_len,:]
                    enc_in = enc_in + pos_embed_enc

                enc_in = enc_in.transpose(0, 1)
                enc_in = enc_in.double()

                # decoder weights
                dec_in=dec_in.to(model.input_embedding.weight.dtype)
                dec_in = model.input_embedding(dec_in)

                pos_embed_dec=pos_embed[:,input_seq_len:,:]
                dec_in = dec_in + pos_embed_dec 
                dec_in = dec_in.transpose(0, 1)

                memory=transformer_encoder(enc_in)
                dec_in = dec_in.to(dtype=torch.float32)
                tgt_mask = torch.triu(torch.ones((output_seq_len,output_seq_len))* float('-inf'), diagonal=1)
                dec_in=dec_in.double()
                memory=memory.double()
                tgt_mask=tgt_mask.double()

                

            elif model_type==4:
                if add_pos_enc:
                    pos_embed = PositionalEncoding(batch_size=batch_size,d_model=d_model, max_len=max_seq_len)
                    pos_embed_enc=pos_embed[:,:input_seq_len,:]
                    enc_in = enc_in + pos_embed_enc

                # decoder weights
                memory=transformer_encoder(enc_in)
                pos_embed_dec=pos_embed[:,input_seq_len:,:]
                decoder_input = dec_in + pos_embed_dec # add from all batches the last positional encoding
                decoder_input = decoder_input.to(dtype=torch.float32)
                tgt_mask = torch.triu(torch.ones((output_seq_len,output_seq_len))* float('-inf'), diagonal=1)
                #output = transformer_decoder(tgt=decoder_input, memory=x, tgt_mask=tgt_mask)
                        
                    
                enc_in = enc_in.double()
            
            if encoder_att:
                attention_maps = extract_selfattention_maps(transformer_encoder,enc_in)
            else:
                attention_maps= extract_selfattention_dec_maps(transformer_decoder,dec_in,memory,tgt_mask)
            


            if n==0:
                att_maps_perbatch=attention_maps
                att_maps_perbatch = torch.stack(att_maps_perbatch)

                # Add another dimension to the tensor with shape (1, 4, C, H, W)
                att_maps_perbatch = att_maps_perbatch.unsqueeze(0)
            else:
                attention_maps = torch.stack(attention_maps)
                attention_maps = attention_maps.unsqueeze(0)
                att_maps_perbatch = torch.cat((att_maps_perbatch, attention_maps), dim=0)
                
                
            n+=1  
        return att_maps_perbatch


import matplotlib.pyplot as plt

def plot_trans_weights(attention_maps,title, batch_num=0, n_sequences=4, cmap='Blues',num_layers=4):
    # Create a figure and axes
    heigh=num_layers*5
    fig, axes = plt.subplots(num_layers, n_sequences, figsize=(25, heigh))

    # Loop through the axes and plot the data
    for i in range(num_layers):
        for j in range(n_sequences):
            if num_layers==1:
                ax=axes[ j]
            else:
                ax = axes[i, j]

            # Plot the data for the corresponding encoder layer and plot number
            img = ax.imshow(attention_maps[batch_num, i, j, :, :], cmap=cmap)
            ax.set_title(f"Enc layer {i+1}, Sequence {j+1}")

            # Set x and y tick positions and labels
            ax.set_xticks(range(attention_maps[batch_num, i, j, :, :].shape[1]))
            ax.set_yticks(range(attention_maps[batch_num, i, j, :, :].shape[0]))
            ax.set_xticklabels(range(attention_maps[batch_num, i, j, :, :].shape[1]))
            ax.set_yticklabels(range(attention_maps[batch_num, i, j, :, :].shape[0]))

    # Create a separate axis for the colorbar
    cax = fig.add_axes([0.95, 0.25, 0.01, 0.5])  # [left, bottom, width, height]

    # Add a colorbar to the colorbar axis
    cbar = fig.colorbar(img, cax=cax)

    # Set the label for the colorbar
    cbar.set_label('Colorbar Label')
    fig.suptitle(title,fontsize=16)

    # Adjust the spacing between subplots
    #fig.tight_layout()
    plt.subplots_adjust(top=0.9)

    # Show the plot
    plt.show()

'''

def plot_trans_weights(attention_maps,batch_num=0,pat_in_batch=0):
        # Create a figure and axes
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))

        # Flatten the axes array for easier indexing
        axes = axes.flatten()

        # Loop through the axes and plot the data
        for i, ax in enumerate(axes):
            # Plot the data for the corresponding day
            if i == 0:
                img = ax.imshow(attention_maps[0,0,0, :, :], cmap=plt.cm.Blues)
                ax.set_title("Enc layer 1")
            elif i == 1:
                img = ax.imshow(attention_maps[0,1,0, :, :], cmap=plt.cm.Blues)
                ax.set_title("Enc layer 2")
            elif i == 2:
                img = ax.imshow(attention_maps[0,2,0, :, :], cmap=plt.cm.Blues)
                ax.set_title("Enc layer 3")
            elif i == 3:
                img = ax.imshow(attention_maps[0,3,0, :, :], cmap=plt.cm.Blues)
                ax.set_title("Enc layer 4")
            
            
            # Set x and y tick positions and labels
            ax.set_xticks(range(attention_maps[0,0,:, :, :].shape[2]))
            ax.set_yticks(range(attention_maps[0,0,:, :, :].shape[1]))
            ax.set_xticklabels(range(attention_maps[0,0,:, :, :].shape[2]))
            ax.set_yticklabels(range(attention_maps[0,0,:, :, :].shape[1]))

        # Add a colorbar to the figure
        fig.colorbar(img, ax=axes)

        # Show the plot
        plt.show()

'''

'''
        
    # Create a figure and axes
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    # Flatten the axes array for easier indexing
    axes = axes.flatten()

    # Loop through the axes and plot the data
    for i, ax in enumerate(axes):
        # Plot the data for the corresponding day
        if i == 0:
            img = ax.imshow(attention_maps[0][0, :, :], cmap=plt.cm.Blues)
            ax.set_title("Enc layer 1")
        elif i == 1:
            img = ax.imshow(attention_maps[1][0, :, :], cmap=plt.cm.Blues)
            ax.set_title("Enc layer 2")
        elif i == 2:
            img = ax.imshow(attention_maps[2][0, :, :], cmap=plt.cm.Blues)
            ax.set_title("Enc layer 3")
        elif i == 3:
            img = ax.imshow(attention_maps[3][0, :, :], cmap=plt.cm.Blues)
            ax.set_title("Enc layer 4")
        
        
        # Set x and y tick positions and labels
        ax.set_xticks(range(attention_maps[i].shape[2]))
        ax.set_yticks(range(attention_maps[i].shape[1]))
        ax.set_xticklabels(range(attention_maps[i].shape[2]))
        ax.set_yticklabels(range(attention_maps[i].shape[1]))

    # Add a colorbar to the figure
    fig.colorbar(img, ax=axes)

    # Show the plot
    plt.show()
'''
