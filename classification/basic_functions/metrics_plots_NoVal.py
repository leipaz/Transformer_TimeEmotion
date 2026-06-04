# DIVERGENCE
import numpy as np

from math import log2
from math import sqrt
from numpy import asarray
 
import torch
import setup_paths

# calculate the kl divergence
def kl_divergence(p, q):
    return np.sum(p * np.log2(p/q), axis=-1)

# calculate the js divergence
def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


import torch.nn.functional as f
def mse_loss(seq1,seq2):
   
    #for seq in range(seq1.shape[1]):
    mse_item= np.mean((seq1 - seq2) ** 2,axis=2)
    return mse_item


def evolution_div_mse(max_seq_len,dataloader,model,d_model,tgt_islog=True):
        trans_div=[]
        trans_mse=[]

        
        for  i, data in enumerate(dataloader):

                en_in=data[0]
                dec_in=data[1]
                tgt=data[2]

                if tgt_islog:
                    tgt=torch.exp(tgt)

                tgt_num=tgt.detach().numpy()

        
            

                # divergence in one batch
                
                output_3days=[]  
                enc_prev=en_in
                dec_prev=dec_in
                for day in range(0,tgt_num.shape[1]):
                        
                        output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
                        enc=enc_prev[:,1:,:]
                        enc_prev=torch.cat((enc,output_trans22),dim=1)
                        dec_prev=output_trans22

                        output_3days.append(output_trans22)

                
                for i in range(0,len(output_3days)):
                        out_tensor=torch.tensor(output_3days[i])
                        if i==0:
                                output_3days_tensor=out_tensor
                        else:
                                output_3days_tensor=torch.cat((output_3days_tensor,out_tensor),dim=1)
                        

                output_3days_numpy=output_3days_tensor.detach().numpy()
                output_3days_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_3days_numpy)
                

                # compute divergergence 
                
                div=js_divergence(output_3days_softmax,tgt_num)


                # mean of divergence by columns (columns is each temporal step)
                hmm_div_mean=np.mean(div,axis=0)
                trans_div.append(hmm_div_mean)

                # compute mse
                mse_item=mse_loss(output_3days_numpy,tgt_num)
                mse_item=np.array(mse_item)
                mse_item=np.mean(mse_item,axis=0)
                trans_mse.append(mse_item)
                
        global_div=np.mean(trans_div,axis=0) # divergence grows as further ahead prediction 
        global_mse=np.mean(trans_mse,axis=0)

        std_div=np.std(trans_div,axis=0)
        std_mse=np.std(trans_mse,axis=0)

        return global_div,global_mse,std_div,std_mse,output_3days_softmax,tgt_num 

def plot_metrics_DayEvol(num_days,metric,std,name,lower_lim,upper_lim, value=False):
    x=np.arange(num_days)
    y = metric 

    # Create a figure and axis object
    fig, ax = plt.subplots()

    # Plot the data with error bars
    ax.errorbar(x, y, yerr=std, fmt='o', capsize=5)

    # Set the x-axis and y-axis labels
    ax.set_xlabel('Prediction days')
    ax.set_ylabel(name)

    # Set the y-axis limits
    ax.set_ylim(lower_lim, upper_lim)

    # Set the title of the plot
    ax.set_title(name + ' vs. prediction day')

    if value:
        for i in range(len(x)):
            plt.text(x[i], y[i]+0.2, f"({np.round(y[i],2)})", ha='center', va='bottom',fontsize=8)

    # Show the plot
    plt.show()
    
# OBTAIN OUTPUT IN TEST PROCESS

def obtain_output_NdaysDec(dataloader,model,max_seq_len,d_model):


    output_global='empty'
    for  i, data in enumerate(dataloader):

        en_in=data[0]
        dec_in=data[1]
        tgt=data[2]

        tgt=torch.exp(tgt)
        tgt_num=tgt.detach().numpy()
    

        # divergence in one batch
        
        output_3days=[]  
        enc_prev=en_in
        dec_prev=dec_in.clone()
        dec_prev[:,1:,:]=0
        
        for day in range(0,dec_prev.shape[1]):
                # loop to obtain the minimum number of decoder elements
               
                output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
                output=output_trans22[:,day,:] # get the output corresponding to the day
                output_3days.append(output)

                if day<dec_prev.shape[1]-1:
                        dec_prev[:,day+1,:]=output # add the new instant to the decoder


        if dec_prev.shape[1]<tgt.shape[1]:

            # if target is longer than original decoder input, continue with inference
            for day in range(0,(tgt.shape[1]-dec_prev.shape[1])):
                # actualize decoder input
                dec=dec_prev[:,1:,:]
                enc_new=dec_prev[:,0,:]

                dec_prev=torch.cat((dec,output),dim=1)

                # actualize encoder input
                enc=enc_prev[:,1:,:]
                enc_prev=torch.cat((enc,enc_new),dim=1)

                output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
                output=output_trans22[:,dec_prev.shape[1]-1,:] # get last output -> for the last decoder input
                output_3days.append(output)
    
       
        for i in range(0,len(output_3days)):
                out_tensor=torch.tensor(output_3days[i])
                if i==0:
                        output_3days_tensor = torch.unsqueeze(out_tensor, dim=1) 
                else:
                        out_tensor = torch.unsqueeze(out_tensor, dim=1)
                        output_3days_tensor=torch.cat((output_3days_tensor,out_tensor),dim=1)
                

        output_3days_numpy=output_3days_tensor.detach().numpy()
        output_3days_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_3days_numpy)
       
        if output_global=='empty':
            output_global=output_3days_numpy
            output_global_softmax=output_3days_softmax

        else:
            output_global=np.vstack((output_global,output_3days_numpy))
            output_global_softmax=np.vstack((output_global_softmax,output_3days_softmax))

    
    return output_global,output_global_softmax


# FUNCTION TO COUNT THE NUMBER OF MATCHES
def obtain_output_NDays_perbatch(data,model,max_seq_len,d_model):


    en_in=data[0]
    dec_in=data[1]
    tgt=data[2]

    tgt=torch.exp(tgt)
    tgt_num=tgt.detach().numpy()


    # divergence in one batch
    
    output_3days=[]  
    enc_prev=en_in
    dec_prev=dec_in.clone()
    dec_prev[:,1:,:]=0
  
    
    for day in range(0,dec_prev.shape[1]):
        
            # loop to obtain the minimum number of decoder elements
            
            output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
            output=output_trans22[:,day,:] # get the output corresponding to the day
            softmax_tensor = torch.softmax(output, dim=1)
            log_output = torch.log(softmax_tensor)
            output_3days.append(softmax_tensor)

            if day<dec_prev.shape[1]-1:
                    dec_prev[:,day+1,:]=dec_in[:,day+1,:] # add the new instant to the decoder


    if dec_prev.shape[1]<tgt.shape[1]:

        # if target is longer than original decoder input, continue with inference
        for day in range(0,(tgt.shape[1]-dec_prev.shape[1])):
            
            # actualize decoder input
            dec=dec_prev[:,1:,:]
            enc_new=dec_prev[:,0,:]

            output = torch.unsqueeze(output, dim=1)
            dec_prev=torch.cat((dec,output),dim=1)

            # actualize encoder input
            enc=enc_prev[:,1:,:]
            enc_new = torch.unsqueeze(enc_new, dim=1)
            enc_prev=torch.cat((enc,enc_new),dim=1)

            output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
            output=output_trans22[:,-1,:] # get last output -> for the last decoder input
            output_3days.append(output)

    
    for i in range(0,len(output_3days)):
            out_tensor=torch.tensor(output_3days[i])
            if i==0:
                    output_3days_tensor = torch.unsqueeze(out_tensor, dim=1) 
            else:
                    out_tensor = torch.unsqueeze(out_tensor, dim=1)
                    output_3days_tensor=torch.cat((output_3days_tensor,out_tensor),dim=1)
            

    output_3days_numpy=output_3days_tensor.detach().numpy()
    output_3days_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_3days_numpy)
    
      
    
    return output_3days_numpy,output_3days_softmax 

def max_positions(matrix):
    max_pos = np.argmax(matrix, axis=2)
    return max_pos.reshape(-1, 1)

'''
def count_matches(vector1, vector2):
    count = 0
    for i in range(len(vector1)):
        if vector1[i] == vector2[i]:
            count += 1
    return count
'''

def count_matches(vector1, vector2):
    if vector1.shape[1]>1:
        count_per_seq=[]
        for seq in range(0,vector1.shape[1]):
            count = 0
            for i in range(vector1.shape[0]):
                if vector1[i,seq,:] == vector2[i,seq,:]:
                    count += 1
            count_per_seq.append(count/vector1.shape[0])

    else:
        count = 0
        for i in range(len(vector1)):
            if vector1[i] == vector2[i]:
                count += 1
        count_per_seq=count/len(vector1)

    return count_per_seq

def error_fashion(dataloader,model,max_seq_len,d_model):

    matches_global=[]
        
    for  i, data in enumerate(dataloader):

        en_in=data[0]
        dec_in=data[1]
        tgt=data[2]

        tgt=torch.exp(tgt)
        tgt_num=tgt.detach().numpy()
    

        # divergence in one batch
        
        output_3days=[]  
        enc_prev=en_in
        dec_prev=dec_in
        for day in range(0,tgt_num.shape[1]):
                
                output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
                enc=enc_prev[:,1:,:]
                enc_prev=torch.cat((enc,output_trans22),dim=1)
                dec_prev=output_trans22

                output_3days.append(output_trans22)

        
        for i in range(0,len(output_3days)):
                out_tensor=torch.tensor(output_3days[i])
                if i==0:
                        output_3days_tensor=out_tensor
                else:
                        output_3days_tensor=torch.cat((output_3days_tensor,out_tensor),dim=1)
                

        output_3days_numpy=output_3days_tensor.detach().numpy()
        output_3days_softmax = np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 2, output_3days_numpy)

        max_tgt=max_positions(tgt_num)
        max_out=max_positions(output_3days_softmax)
        if tgt_num.shape[1]>0:
            max_tgt=max_tgt.reshape((tgt_num.shape[0],tgt_num.shape[1],1))
            max_out=max_out.reshape((tgt_num.shape[0],tgt_num.shape[1],1))

      
        matches = count_matches(max_tgt, max_out)
        matches_global.append(matches)

    if isinstance(matches, list):
        mean_matches=np.mean(matches_global,axis=0)
        std_matches=np.std(matches_global,axis=0)
    else:
        mean_matches=matches
        std_matches=0
        


    '''
    if len(matches)>1:
        mean_matches=np.mean(matches_global,axis=0)
        std_matches=np.std(matches_global,axis=0)
    else:
        mean_matches=np.mean(matches_global)
    '''    

    return mean_matches,std_matches # adapt function to multiple day prediction

def error_fashion_NdaysTransformer(dataloader,model,max_seq_len,d_model):

    matches_global=[]

        
    for  i, data in enumerate(dataloader):

        en_in=data[0]
        dec_in=data[1]
        tgt=data[2]

        tgt=torch.exp(tgt)
        tgt_num=tgt.detach().numpy()

        output_3days_numpy,output_3days_softmax=obtain_output_NDays_perbatch(data,model,max_seq_len,d_model)

        max_tgt=max_positions(tgt_num)
        max_out=max_positions(output_3days_softmax)
        if tgt_num.shape[1]>0:
            max_tgt=max_tgt.reshape((tgt_num.shape[0],tgt_num.shape[1],1))
            max_out=max_out.reshape((tgt_num.shape[0],tgt_num.shape[1],1))

      
        matches = count_matches(max_tgt, max_out)
        matches_global.append(matches)

    if isinstance(matches, list):
        mean_matches=np.mean(matches_global,axis=0)
        std_matches=np.std(matches_global,axis=0)
    else:
        mean_matches=matches
        std_matches=0
        

    return mean_matches,std_matches 


## PLOT FUNCTIONS

import numpy as np
import torch
from torch import nn
from torch import optim
import matplotlib.pyplot as plt

def plot_loss(train_loss,val_loss):
  plt.figure()
  plt.plot(train_loss,'-b',label='Training Loss')
  plt.plot(val_loss,'-r',label='Validation Loss')

  plt.title('Loss during training/validation')
  plt.xlabel('Epochs')
  plt.ylabel('Loss')
  plt.legend()
  plt.grid()


def get_output_3subsets(dataloader,model,max_seq_len,d_model,logprob=False):
  enc_in,dec_in,tgt= next(iter(dataloader))
  
  target=torch.exp(tgt)
  target = target.type(torch.float32)

  output = model(enc_in,dec_in,max_seq_len,d_model,logprob=False)
 
  #print(target.shape)


  one_pred=torch.squeeze(output,1).detach().numpy()

  if logprob:
    one_pred=np.apply_along_axis(lambda x: np.exp(x) / np.sum(np.exp(x)), 1, one_pred)


  one_target=torch.squeeze(target,1).detach().numpy()

  return one_target,one_pred


def get_output_3subsets_perday(dataloader,model,day,max_seq_len,d_model):
  enc_in,dec_in,tgt= next(iter(dataloader))
  
  target=torch.exp(tgt)
  target = target.type(torch.float32)

  output = model(enc_in,dec_in,max_seq_len,d_model)
  
  #print(target.shape)


  one_pred=torch.squeeze(output,1).detach().numpy()
  one_target=torch.squeeze(target,1).detach().numpy()
  #print(one_pred)
  #print(one_target.shape)

  return one_target[:,day,:],one_pred[:,day,:]


import matplotlib.pyplot as plt

def plot_following_day(one_pred,one_target):
    
  fig, axs = plt.subplots(4, 4)
  fig.set_figheight(10)
  fig.set_figwidth(20)

  for sam in range(0,int(len(one_pred)/4)): 
    sample= sam* (int(len(one_pred)/4)-1)        

    axs[0, sam].plot( one_pred[sample],label='Pred probs')  # Works now
    axs[0, sam].plot( one_target[sample],label='Target probs')  # Works now
    axs[0, sam].set_title('Sample '+ str(sample))
  

    axs[1, sam].plot( one_pred[sample+1],label='Pred probs')  # Works now
    axs[1, sam].plot( one_target[sample+1],label='Target probs')  # Works now
    axs[1, sam].set_title('Sample '+ str(sample+1))
    axs[1, sam].legend()

    axs[2, sam].plot( one_pred[sample+2],label='Pred probs')  # Works now
    axs[2, sam].plot( one_target[sample+2],label='Target probs')  # Works now
    axs[2, sam].set_title('Sample '+ str(sample+2))
    axs[2, sam].legend()

    axs[3, sam].plot( one_pred[sample+3],label='Pred probs')  # Works now
    axs[3, sam].plot( one_target[sample+3],label='Target probs')  # Works now
    axs[3, sam].set_title('Sample '+ str(sample+3))
    axs[3, sam].legend()


import matplotlib.pyplot as plt

def plot_multiple_day(one_pred,one_target,day):
    
  fig, axs = plt.subplots(4, 4)
  fig.set_figheight(10)
  fig.set_figwidth(20)
  fig.suptitle('State prediction day: ' + str(day),fontsize=18)

  for sam in range(0,int(len(one_pred)/4)): 
    sample= sam* (int(len(one_pred)/4)-1)        

    axs[0, sam].plot( one_pred[sample],label='Pred probs')  # Works now
    axs[0, sam].plot( one_target[sample],label='Target probs')  # Works now
    axs[0, sam].set_title('Sample '+ str(sample))
  

    axs[1, sam].plot( one_pred[sample+1],label='Pred probs')  # Works now
    axs[1, sam].plot( one_target[sample+1],label='Target probs')  # Works now
    axs[1, sam].set_title('Sample '+ str(sample+1))
    axs[1, sam].legend()

    axs[2, sam].plot( one_pred[sample+2],label='Pred probs')  # Works now
    axs[2, sam].plot( one_target[sample+2],label='Target probs')  # Works now
    axs[2, sam].set_title('Sample '+ str(sample+2))
    axs[2, sam].legend()

    axs[3, sam].plot( one_pred[sample+3],label='Pred probs')  # Works now
    axs[3, sam].plot( one_target[sample+3],label='Target probs')  # Works now
    axs[3, sam].set_title('Sample '+ str(sample+3))
    axs[3, sam].legend()


def obtain_prediction_N_days (max_seq_len,dataloader,model,d_model,tgt_islog=True):

        en_in,dec_in,tgt= next(iter(dataloader))
        target=torch.exp(tgt)
        target = target.type(torch.float32)

        output_N_days=[]  
        enc_prev=en_in
        dec_prev=dec_in
        for day in range(0,target.shape[1]):
                
                output_trans22 = model(enc_prev,dec_prev,max_seq_len,d_model)
                enc=enc_prev[:,1:,:]
                enc_prev=torch.cat((enc,output_trans22),dim=1)
                dec_prev=output_trans22

                output_N_days.append(output_trans22)


        for i in range(0,len(output_N_days)):
                out_tensor=torch.tensor(output_N_days[i])
                if i==0:
                        output_3days_tensor=out_tensor
                else:
                        output_3days_tensor=torch.cat((output_3days_tensor,out_tensor),dim=1)
                
        tgt_N_days_numpy=target.detach().numpy()
        output_N_days=output_3days_tensor.detach().numpy()
        
        return tgt_N_days_numpy,output_N_days
