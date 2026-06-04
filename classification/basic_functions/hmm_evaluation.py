import torch
import torch.nn.functional as f
import numpy as np

import setup_paths


# calculate the kl divergence
def kl_divergence_num(p, q):
    return np.sum(p * np.log2(p/q), axis=-1)

# calculate the js divergence
def js_divergence_num(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence_num(p, m) + 0.5 * kl_divergence_num(q, m)

def mse_loss(seq1,seq2):

    #for seq in range(seq1.shape[1]):
    mse_item= np.mean((seq1 - seq2) ** 2,axis=2)
    return mse_item

def max_positions(matrix):
    max_pos = np.argmax(matrix, axis=2)
    return max_pos.reshape(-1, 1)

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


def hmm_day_evolution(dataloader, A):
    # A: transition matrix

    hmm_div=[]
    hmm_mse=[]
    hmm_matches_global=[]

    for  batch_num, data in enumerate(dataloader):


        en_input=data[0]
        dec_in=data[1]
        tgt=data[2]

        dec_num=dec_in.detach().numpy()
        tgt_num=tgt.detach().numpy()

        # divergence in one batch

        output_pred=[]
        previ=dec_num[:,0,:]

        for i in range(0,dec_in.shape[1]):

          preds=[]
          for row in range(0,dec_num[:,0,:].shape[0]):

            pred=np.dot(previ[row,:], A, out=None)
            preds.append(pred)

          preds = np.array(preds)

          output_pred.append(preds)
          previ=preds
        output_pred=np.array(output_pred)

        # reorder the hmm outputs

        output_hmm=np.zeros((dec_num.shape))
        for batch in range(0,dec_num.shape[0]):
          for seq in range(0,dec_num.shape[1]):
            output_hmm[batch,seq,:]=output_pred[seq,batch,:]


        # compute divergergence
        div=js_divergence_num(output_hmm,tgt_num)

        # mean of divergence by columns (columns is each temporal step)
        hmm_div_mean=np.mean(div,axis=0)

        hmm_div.append(hmm_div_mean)

        # compute mse
        mse_item=mse_loss(output_hmm,tgt_num)
        mse_item=np.array(mse_item)
        mse_item=np.mean(mse_item,axis=0)
        hmm_mse.append(mse_item)


        max_tgt=max_positions(tgt_num)
        max_out=max_positions(output_hmm)
        if tgt_num.shape[1]>0:
            max_tgt=max_tgt.reshape((tgt_num.shape[0],tgt_num.shape[1],1))
            max_out=max_out.reshape((tgt_num.shape[0],tgt_num.shape[1],1))


        matches = count_matches(max_tgt, max_out)
        hmm_matches_global.append(matches)
        #print('mathces one batch: ',hmm_matches_global[-1])

    hmm_matches_global=np.array(hmm_matches_global)
    #print('global div',hmm_div)
    #print('mathces before mean',hmm_matches_global)
    if len(matches)>1:
        global_matches=np.mean(hmm_matches_global,axis=0)
        std_matches=np.std(hmm_matches_global,axis=0)

    else:
        global_matches=np.mean(hmm_matches_global)

    #print('mathces after mean',global_matches)

    global_div=np.mean(hmm_div,axis=0) # divergence grows as further ahead prediction
    std_div=np.std(hmm_div,axis=0)

    global_mse=np.mean(hmm_mse,axis=0)
    std_mse=np.std(hmm_mse,axis=0)

    return global_matches, std_matches, global_div,std_div,global_mse,std_mse, output_hmm,tgt_num


def obtain_output_NDays_perbatch_hmm(dec_in,tgt_in,A):
        dec_num=dec_in.detach().numpy()
        tgt_num=tgt_in.detach().numpy()
        output_pred=[]
        previ=dec_num[:,0,:]

        for i in range(0,dec_in.shape[1]):
        
          preds=[]
          for row in range(0,dec_num[:,0,:].shape[0]):

            pred=np.dot(previ[row,:], A, out=None)
            preds.append(pred)

          preds = np.array(preds)

          output_pred.append(preds)
          previ=preds

        output_pred=np.array(output_pred)

        # reorder the hmm outputs

        output_hmm=np.zeros((tgt_num.shape))
        for batch in range(0,tgt_num.shape[0]):
          for seq in range(0,tgt_num.shape[1]):
            output_hmm[batch,seq,:]=output_pred[seq,batch,:]

   
        return output_hmm


def get_dataset_from_hmm(dataloader,A):

    complete_dataset=[]
        
    for  i, data in enumerate(dataloader):
      
        en_in=data[0]
        en_in_numpy=en_in.detach().numpy()
        dec_in=data[1]
        tgt=data[2]
        label=data[3]
        label_numpy=label.detach().numpy()
    
        tgt=torch.exp(tgt)
        tgt_num=tgt.detach().numpy()

        output_3days_numpy=obtain_output_NDays_perbatch_hmm(dec_in,tgt,A)
        data_seq = np.concatenate((en_in_numpy, output_3days_numpy), axis=1)
 
    
        if i==0:
            complete_dataset=data_seq
            complete_labels=label_numpy
        else:
            complete_dataset=np.concatenate((complete_dataset,data_seq),axis=0)
            complete_labels=np.concatenate((complete_labels,label_numpy))

    return complete_dataset,complete_labels


def get_dataset_from_hmm_selectinglastDay(dataloader,A,day):

    complete_dataset=[]
    for  i, data in enumerate(dataloader):
      
        en_in=data[0]
        en_in_numpy=en_in.detach().numpy()
        dec_in=data[1]
        tgt=data[2]
        label=data[3]
        label_numpy=label.detach().numpy()
    
        tgt=torch.exp(tgt)
        
        output_3days_numpy=obtain_output_NDays_perbatch_hmm(dec_in,tgt,A)
        
        
        if day==0:
            output_tillselected_day=output_3days_numpy[:,day,:]
            output_tillselected_day = np.expand_dims(output_tillselected_day, axis=1)
        else:
            output_tillselected_day=output_3days_numpy[:,:day+1,:]
            

        data_seq = np.concatenate((en_in_numpy, output_tillselected_day), axis=1)
      
 
        if i==0:
            complete_dataset=data_seq
            complete_labels=label_numpy
        else:
            complete_dataset=np.concatenate((complete_dataset,data_seq),axis=0)
            complete_labels=np.concatenate((complete_labels,label_numpy))

    
    return complete_dataset,complete_labels
