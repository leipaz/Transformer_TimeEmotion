import numpy as np
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F
from Transformer_timeseries.basic_functions import dataloaders, metrics_plots,transformers,classification_func
#import wandb
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def obtain_output_array(dataloader,model,max_seq_len,d_model,apply_soft=False,apply_squeeze=True):

    for i, data  in enumerate(dataloader):

            val_inputs=data[0]
            val_dec_input=data[1]
            val_targets=data[2]
            val_labels=data[3]

            transformer_output = model(val_inputs,val_dec_input,max_seq_len,d_model)
            
            classification_output = model.classification_layer(transformer_output)
            if apply_soft:
                classification_output = F.softmax(classification_output, dim=2)
            if apply_squeeze:
                classification_output=np.squeeze(classification_output,1)

            val_labels=val_labels.detach().numpy().reshape(16,1)

            if i==0:
                    val_global_outputs=classification_output.detach().numpy()
                    val_global_targets=val_labels
            else:
                    val_global_outputs=np.vstack((val_global_outputs,classification_output.detach().numpy()))
                    val_global_targets=np.vstack((val_global_targets,val_labels))
    return val_global_outputs,val_global_targets

def obtain_output_array_Ndays(dataloader,model,max_seq_len,d_model,apply_soft=True,apply_squeeze=False):

    for i, data  in enumerate(dataloader):

            val_inputs=data[0]
            val_dec_input=data[1]
            val_targets=data[2]
            val_labels=data[3]

            output_3days_numpy,output_3days_softmax = metrics_plots.obtain_output_NDays_perbatch(data,model,max_seq_len,d_model)
            transformer_output=output_3days_softmax[:,val_targets.shape[1]-1,:]
            transformer_output = torch.from_numpy(transformer_output)
            classification_output = model.classification_layer(transformer_output)
         
            if apply_soft:
                classification_output = F.softmax(classification_output, dim=1)
            if apply_squeeze:
                classification_output=np.squeeze(classification_output,1)

            val_labels=val_labels.detach().numpy().reshape(16,1)
            

            if i==0:
                    val_global_outputs=classification_output.detach().numpy()
                    val_global_targets=val_labels
            else:
                    val_global_outputs=np.vstack((val_global_outputs,classification_output.detach().numpy()))
                    val_global_targets=np.vstack((val_global_targets,val_labels))
    return val_global_outputs,val_global_targets 


def obtain_output_array_Ndays_nonLinear(dataloader,model_trans,model_class,max_seq_len,d_model,apply_soft=False,apply_squeeze=False):
    for i, data  in enumerate(dataloader):

            val_inputs=data[0]
            val_dec_input=data[1]
            val_targets=data[2]
            val_labels=data[3]

            output_3days_numpy,output_3days_softmax = metrics_plots.obtain_output_NDays_perbatch(data,model_trans,max_seq_len,d_model)
            transformer_output=output_3days_softmax[:,val_targets.shape[1]-1,:]
            transformer_output = torch.from_numpy(transformer_output)
            classification_output = model_class(transformer_output)
         
            if apply_soft:
                classification_output = F.softmax(classification_output, dim=1)
            if apply_squeeze:
                classification_output=np.squeeze(classification_output,1)

            val_labels=val_labels.detach().numpy().reshape(16,1)
            

            if i==0:
                    val_global_outputs=classification_output.detach().numpy()
                    val_global_targets=val_labels
            else:
                    val_global_outputs=np.vstack((val_global_outputs,classification_output.detach().numpy()))
                    val_global_targets=np.vstack((val_global_targets,val_labels))
    return val_global_outputs,val_global_targets 


    

def obtain_output_concdays(dataloader,model_trans,model_clas,max_seq_len,d_model,apply_soft=False,apply_squeeze=True,NDays_ahead=False,complete_enc=True):

    for i, data  in enumerate(dataloader):

            val_inputs=data[0]
            val_dec_input=data[1]
            val_targets=data[2]
            val_labels=data[3]

            if NDays_ahead:
                transformer_output = output_trans_onebatch_complete_Ndays(data,model_trans,max_seq_len,d_model,complete_enc=complete_enc)
            else:
                transformer_output=output_trans_onebatch_complete(val_inputs,val_dec_input,val_targets,model_trans,max_seq_len,d_model)

            transformer_output=torch.tensor(transformer_output, dtype=torch.float32)
            classification_output = model_clas(transformer_output)

            if apply_soft:
                classification_output = F.softmax(classification_output, dim=2)
            if apply_squeeze:
                classification_output=np.squeeze(classification_output,1)

            val_labels=val_labels.detach().numpy().reshape(16,1)

            if i==0:
                    val_global_outputs=classification_output.detach().numpy()
                    val_global_targets=val_labels
            else:
                    val_global_outputs=np.vstack((val_global_outputs,classification_output.detach().numpy()))
                    val_global_targets=np.vstack((val_global_targets,val_labels))
    return val_global_outputs,val_global_targets

    

def obtain_output_decoder(dataloader,model_trans,model_clas,max_seq_len,d_model,prev_days,apply_soft=False,apply_squeeze=False):

    for i, data  in enumerate(dataloader):

            val_inputs=data[0]
            val_dec_input=data[1]
            val_targets=data[2]
            val_labels=data[3]


            batch_size, input_seq_len, input_dim = val_inputs.size()
            x=val_inputs
            x = x.to(model_trans.input_embedding.weight.dtype) 
            x = model_trans.input_embedding(x)

            pos_embed = transformers.positional_encoding(max_seq_len, d_model,batch_size)

            pos_embed_enc=pos_embed[:,:input_seq_len,:]
            x = x + pos_embed_enc
            x = x.transpose(0, 1)
            encoded_output = model_trans.encoder(x)
            encoded_output = encoded_output.transpose(0, 1)
            encoded_output = encoded_output[:,-prev_days:,:] 

            encoded_output = torch.cat(encoded_output.unbind(dim=1), dim=1)
            classification_output = model_clas(encoded_output) 


            if apply_soft:
                classification_output = F.softmax(classification_output, dim=2)
            if apply_squeeze:
                classification_output=np.squeeze(classification_output,1)

            val_labels=val_labels.detach().numpy().reshape(16,1)

            if i==0:
                    val_global_outputs=classification_output.detach().numpy()
                    val_global_targets=val_labels
            else:
                    val_global_outputs=np.vstack((val_global_outputs,classification_output.detach().numpy()))
                    val_global_targets=np.vstack((val_global_targets,val_labels))
    return val_global_outputs,val_global_targets 


def cal_auc(val_global_outputs,val_global_targets,print_auc=True):
    aucs=[]
    for class_label in range(0,val_global_outputs.shape[1]):
        class_probs = val_global_outputs[:, class_label]
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1

        # compute AUC
        auc = roc_auc_score(binary_targets, class_probs)
        aucs.append(auc)
        if print_auc:
            print('AUC class: ',class_label,' - ',auc)
    mean_auc=np.mean(aucs)

    if print_auc:
        print('Mean auc: ', mean_auc)

    return aucs

from sklearn.metrics import accuracy_score 

def cal_accuracy(val_outputs,val_targets):
    predicted_classes = np.argmax(val_outputs, axis=1)
    accuracy = accuracy_score(val_targets, predicted_classes)

    print("Accuracy:", accuracy)
    return accuracy

from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt


def compute_roc_curve(val_global_outputs,val_global_targets):
    fprs=[]
    tprs=[]
    

    for class_label in range(0,val_global_outputs.shape[1]):
 
        class_probs = val_global_outputs[:, class_label]
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        fpr, tpr, thresholds = roc_curve(binary_targets, class_probs)
        fprs.append(fpr)
        tprs.append(tpr)

    aucs=cal_auc(val_global_outputs,val_global_targets,print_auc=False)


    plt.plot(fprs[0], tprs[0],label='class 0 - (AUC = %0.3f)' % aucs[0],color='blue')
    plt.plot(fprs[1], tprs[1],label='class 1 - (AUC = %0.3f)' % aucs[1],color='green')
    plt.plot(fprs[2], tprs[2],label='class 2 - (AUC = %0.3f)' % aucs[2],color='red')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.show()

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

def compute_roc_curve_micro(val_global_outputs, val_global_targets,title,save=False,upload_wb=False,path=None):
    num_classes = val_global_outputs.shape[1]
    fprs = []
    tprs = []
    aucs = []

    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
        colors = ['blue', 'green']
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))
        colors = ['blue', 'green','red']
    

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        fpr, tpr, _ = roc_curve(binary_targets.ravel(), class_probs.ravel())
        fprs.append(fpr)
        tprs.append(tpr)
        aucs.append(auc(fpr, tpr))


    micro_tp, micro_fp, _ = roc_curve(multiclass_targets.ravel(), val_global_outputs.ravel())
    aucs.append(auc(micro_tp, micro_fp))


    '''
    plt.figure()
    # Adjust as per the number of classes  'red'
    for class_label in range(num_classes):
        plt.plot(fprs[class_label], tprs[class_label],
                 label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                 color=colors[class_label])
    plt.plot(micro_tp,micro_fp,label='Micro - average (AUC = %0.3f)' % aucs[num_classes],color='black')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.title(title)
    plt.show()
    '''


    fig, ax = plt.subplots()  # Create a figure and axes
    for class_label in range(num_classes):
        ax.plot(fprs[class_label], tprs[class_label],
                label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                color=colors[class_label])
    ax.plot(micro_tp, micro_fp,
            label='Micro - average (AUC = %0.3f)' % aucs[num_classes], color='black')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend()
    ax.set_title(title)
    plt.show()

    if save:
        roc_plot_path=path+title+'.png'
        fig.savefig(roc_plot_path)

    '''if upload_wb:
        # Log the image to Weights and Biases
        wandb.log({"roc_curve": wandb.Image(roc_plot_path)})'''


from sklearn.metrics import precision_recall_curve, auc

def compute_precision_recall_curve_micro(val_global_outputs, val_global_targets,title, save=False,upload_wb=False,path=None):
    num_classes = val_global_outputs.shape[1]
    precisions = []
    recalls = []
    aucs = []

    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
        colors = ['blue', 'green']
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))
        colors = ['blue', 'green','red']

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        precision, recall, _ = precision_recall_curve(binary_targets.ravel(), class_probs.ravel())
        precisions.append(precision)
        recalls.append(recall)
        aucs.append(auc(recall, precision))

    micro_precision, micro_recall, _ = precision_recall_curve(multiclass_targets.ravel(), val_global_outputs.ravel())
    aucs.append(auc(micro_recall, micro_precision))

    '''
    plt.figure()
  
    for class_label in range(num_classes):
        plt.plot(recalls[class_label], precisions[class_label],
                 label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                 color=colors[class_label])
    plt.plot(micro_recall, micro_precision, label='Micro - average (AUC = {:0.3f})'.format(aucs[num_classes]), color='black')

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.title(title)
    plt.show()
    '''

    fig, ax = plt.subplots()  # Create a figure and axes
    for class_label in range(num_classes):
        ax.plot(recalls[class_label], precisions[class_label],
                 label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                 color=colors[class_label])
    ax.plot(micro_recall, micro_precision,
            label='Micro - average (AUC = {:0.3f})'.format(aucs[num_classes]), color='black')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend()
    ax.set_title(title)
    # Show the plot
    plt.show()

    if save:
        pr_plot_path=path+title+'.png'
        fig.savefig(pr_plot_path, bbox_inches='tight')  # Save the entire plot
    
    '''if upload_wb:
        wandb.log({"pr_curve": wandb.Image(pr_plot_path)})'''


'''def compute_roc_macro_weighted_II(val_global_outputs, val_global_targets, title, save=False, upload_wb=False, path=None):
    num_classes = val_global_outputs.shape[1]
    fprs = []
    tprs = []
    aucs = []

    color_names = list(plt.rcParams['axes.prop_cycle'].by_key()['color'])

    # Extract the first 'num_classes' color names
    colors = color_names[:num_classes]

    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
        # colors = ['blue', 'green']
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))
        # colors = ['blue', 'green', 'red']

    common_fpr = np.linspace(0, 1, 100)  # Define a common FPR axis

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        fpr, tpr, _ = roc_curve(binary_targets.ravel(), class_probs.ravel())
        interpolated_tpr = np.interp(common_fpr, fpr, tpr)  # Interpolate TPR to common FPR axis
        fprs.append(common_fpr)
        tprs.append(interpolated_tpr)
        aucs.append(auc(common_fpr, interpolated_tpr))

    # Calculate macro-average
    macro_tpr = np.mean(tprs, axis=0)
    macro_auc = auc(common_fpr, macro_tpr)
    aucs.append(macro_auc)

    # Calculate weighted-average
    weights = np.sum(multiclass_targets, axis=0) / np.sum(multiclass_targets)
    weights=np.reshape(weights, (-1, 1))
    weighted_tpr = np.sum(np.array(tprs) * weights, axis=0)
    weighted_auc = auc(common_fpr, weighted_tpr)
    aucs.append(weighted_auc)

    fig, ax = plt.subplots()
    for class_label in range(num_classes):
        ax.plot(fprs[class_label], tprs[class_label],
                label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                color=colors[class_label])
    ax.plot(common_fpr, macro_tpr,
            label='Macro - average (AUC = %0.3f)' % macro_auc, color='black')
    ax.plot(common_fpr, weighted_tpr,
            label='Weighted - average (AUC = %0.3f)' % weighted_auc, color='orange')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend()
    ax.set_title(title)
    plt.show()

    if save:
        roc_plot_path = path + title + '.png'
        fig.savefig(roc_plot_path)'''


        
        
def compute_roc_macro_weighted_II(val_global_outputs, val_global_targets, title, save=False, upload_wb=False, path=None):
    num_classes = val_global_outputs.shape[1]
    fprs = []
    tprs = []
    aucs = []

    color_names = list(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    colors = color_names[:num_classes]

    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))

    common_fpr = np.linspace(0, 1, 100)  # Define a common FPR axis

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        fpr, tpr, _ = roc_curve(binary_targets.ravel(), class_probs.ravel())
        interpolated_tpr = np.interp(common_fpr, fpr, tpr)  # Interpolate TPR to common FPR axis
        fprs.append(common_fpr)
        tprs.append(interpolated_tpr)
        aucs.append(auc(common_fpr, interpolated_tpr))

    macro_tpr = np.mean(tprs, axis=0)
    macro_auc = auc(common_fpr, macro_tpr)
    aucs.append(macro_auc)

    weights = np.sum(multiclass_targets, axis=0) / np.sum(multiclass_targets)
    weights = np.reshape(weights, (-1, 1))
    weighted_tpr = np.sum(np.array(tprs) * weights, axis=0)
    weighted_auc = auc(common_fpr, weighted_tpr)
    aucs.append(weighted_auc)

    fig, ax = plt.subplots()
    for class_label in range(num_classes):
        ax.plot(fprs[class_label], tprs[class_label],
                label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                color=colors[class_label])
    ax.plot(common_fpr, macro_tpr,
            label='Macro - average (AUC = %0.3f)' % macro_auc, color='black')
    ax.plot(common_fpr, weighted_tpr,
            label='Weighted - average (AUC = %0.3f)' % weighted_auc, color='orange')

    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend()
    ax.set_title(title)
    plt.show()

    if save:
        roc_plot_path = path + title + '.png'
        fig.savefig(roc_plot_path)

    return common_fpr, weighted_tpr,weighted_auc

def compute_aucs(val_global_outputs, val_global_targets, save=False, upload_wb=False, path=None):
    num_classes = val_global_outputs.shape[1]
    fprs = []
    tprs = []
    aucs = []


    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
        # colors = ['blue', 'green']
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))
        # colors = ['blue', 'green', 'red']

    common_fpr = np.linspace(0, 1, 100)  # Define a common FPR axis

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        fpr, tpr, _ = roc_curve(binary_targets.ravel(), class_probs.ravel())
        interpolated_tpr = np.interp(common_fpr, fpr, tpr)  # Interpolate TPR to common FPR axis
        fprs.append(common_fpr)
        tprs.append(interpolated_tpr)
        aucs.append(auc(common_fpr, interpolated_tpr))

    # Calculate macro-average
    macro_tpr = np.mean(tprs, axis=0)
    macro_auc = auc(common_fpr, macro_tpr)
    aucs.append(macro_auc)

    # Calculate weighted-average
    weights = np.sum(multiclass_targets, axis=0) / np.sum(multiclass_targets)
    weights=np.reshape(weights, (-1, 1))
    weighted_tpr = np.sum(np.array(tprs) * weights, axis=0)
    weighted_auc = auc(common_fpr, weighted_tpr)
    aucs.append(weighted_auc)
    
    return aucs

def compute_precision_recall_curve_macro_weighted(val_global_outputs, val_global_targets, title, save=False, upload_wb=False, path=None):
    num_classes = val_global_outputs.shape[1]
    precisions = []
    recalls = []
    aucs = []

    color_names = list(plt.rcParams['axes.prop_cycle'].by_key()['color'])
    colors = color_names[:num_classes]

    if num_classes == 2:
        labels = label_binarize(val_global_targets, classes=[0, 1])
        multiclass_targets = np.column_stack((1 - labels, labels))
        #colors = ['blue', 'green']
    else:
        multiclass_targets = label_binarize(val_global_targets, classes=np.arange(num_classes))
        #colors = ['blue', 'green', 'red']

    common_recalls = np.linspace(0, 1, 1000)  # Define a common recall axis with more points

    for class_label in range(num_classes):
        binary_targets = np.zeros_like(val_global_targets)
        binary_targets[val_global_targets == class_label] = 1
        class_probs = val_global_outputs[:, class_label]
        precision, recall, _ = precision_recall_curve(binary_targets.ravel(), class_probs.ravel())
        interpolated_preecision = np.interp(common_recalls, precision, recall) 
        precisions.append(interpolated_preecision)
        recalls.append(common_recalls)
        aucs.append(auc(common_recalls, interpolated_preecision))


    # Calculate macro-average
    macro_precision = np.mean(precisions, axis=0)
    macro_auc = auc(common_recalls, macro_precision)
    aucs.append(macro_auc)

    # Calculate weighted-average
    weights = np.sum(multiclass_targets, axis=0) / np.sum(multiclass_targets)
    weights=np.reshape(weights, (-1, 1))
    weighted_precision = np.sum(np.array(precisions) * weights, axis=0)
    weighted_auc = auc(common_recalls, weighted_precision)
    aucs.append(weighted_auc)


    fig, ax = plt.subplots()  # Create a figure and axes
    for class_label in range(num_classes):
        ax.plot(recalls[class_label], precisions[class_label],
                 label='class {} - (AUC = {:0.3f})'.format(class_label, aucs[class_label]),
                 color=colors[class_label])
    ax.plot(common_recalls, macro_precision,
            label='Macro - average (AUC = {:0.3f})'.format(aucs[num_classes]), color='black')
    ax.plot(common_recalls, weighted_precision,
            label='Weighted - average (AUC = {:0.3f})'.format(aucs[-1]), color='orange')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.legend()
    ax.set_title(title)
    plt.show()

    if save:
        pr_plot_path = path + title + '_pr_curve.png'
        fig.savefig(pr_plot_path, bbox_inches='tight')  # Save the entire plot
    
    '''if upload_wb:
        wandb.log({"pr_curve": wandb.Image(pr_plot_path)})'''

import torch
import torch.nn as nn
import torch.nn.functional as F

class NonLinearNet(nn.Module):
    def __init__(self, d_model_out, num_classes, dropout_rate=0.5):
        super(NonLinearNet, self).__init__()
        self.fc1 = nn.Linear(d_model_out, 64)  # First hidden layer
        self.bn1 = nn.BatchNorm1d(64)  # Batch normalization after fc1
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, 32)  # Second hidden layer
        self.bn2 = nn.BatchNorm1d(32)  # Batch normalization after fc2
        dropout_rate_2=max(0,dropout_rate-0.2)
        self.dropout2 = nn.Dropout(dropout_rate_2)
        self.fc3 = nn.Linear(32, 32)  # Third hidden layer
        self.bn3 = nn.BatchNorm1d(32)  # Batch normalization after fc3
       

        self.classification_layer = nn.Linear(32, num_classes)  # Output layer

    def forward(self, x):
        x= torch.squeeze(self.fc1(x), dim=1)
        x = F.relu(self.bn1(x))  # Apply ReLU and batch normalization to fc1
        x = self.dropout1(x)  # Apply dropout to the first hidden layer
        x= torch.squeeze(self.fc2(x), dim=1)
        x = F.relu(self.bn2(x))  # Apply ReLU and batch normalization to fc2
        x = self.dropout2(x)  # Apply dropout to the second hidden layer
        x= torch.squeeze(self.fc3(x), dim=1)
        x = F.relu(self.bn3(x))  # Apply ReLU and batch normalization to fc3
        x = self.classification_layer(x)  # Output layer without activation function
        x = F.softmax(x, dim=1) 
        return x

class NonLinearNet_dec(nn.Module):
    def __init__(self, d_model_out, num_classes, dropout_rate=0.5):
        super(NonLinearNet_dec, self).__init__()
        self.fc1 = nn.Linear(d_model_out, 120)  # First hidden layer
        self.bn1 = nn.BatchNorm1d(120)  # Batch normalization after fc1
       
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(120, 64)  # Second hidden layer
        self.bn2 = nn.BatchNorm1d(64)  # Batch normalization after fc2
        dropout_rate_2=max(0,dropout_rate-0.1)
        self.dropout2 = nn.Dropout(dropout_rate_2)
        self.fc3 = nn.Linear(64, 32)  # Third hidden layer
        self.bn3 = nn.BatchNorm1d(32)  # Batch normalization after fc3
       

        self.classification_layer = nn.Linear(32, num_classes)  # Output layer

    def forward(self, x):
        x= torch.squeeze(self.fc1(x), dim=1)
        x = F.relu(self.bn1(x))  # Apply ReLU and batch normalization to fc1
        x = self.dropout1(x)  # Apply dropout to the first hidden layer
        x= torch.squeeze(self.fc2(x), dim=1)
        x = F.relu(self.bn2(x))  # Apply ReLU and batch normalization to fc2
        x = self.dropout2(x)  # Apply dropout to the second hidden layer
        x= torch.squeeze(self.fc3(x), dim=1)
        x = F.relu(self.bn3(x))  # Apply ReLU and batch normalization to fc3
        x = self.classification_layer(x)  # Output layer without activation function
        x = F.softmax(x, dim=1) 
        return x


def output_trans_onebatch_complete(enc,dec,tgt,trans_model,max_seq_len,d_model):

        transformer_output = trans_model(enc, dec, max_seq_len, d_model)

        # encoder + decoder
        enc_prev=enc[:,dec.shape[1]-1:,:]
        vector = torch.cat(enc_prev.unbind(dim=1), dim=1)

        # + trans output
        output=torch.tensor(transformer_output, dtype=torch.float32)
        vector_trans = torch.cat(output.unbind(dim=1), dim=1)
        conc_enc_out= torch.cat((vector,  vector_trans), dim=1)
        

        return conc_enc_out

def output_trans_onebatch_complete_Ndays(data,trans_model,max_seq_len,d_model,complete_enc=False):
        enc=data[0]
        dec=data[1]
        tgt=data[2]
        label=data[3]

        output_3days_numpy,output_3days_softmax = metrics_plots.obtain_output_NDays_perbatch(data,trans_model,max_seq_len,d_model)
       
        # encoder + decoder
        if complete_enc:
            enc_prev=enc
        else:
            enc_prev=enc[:,output_3days_softmax.shape[1]-1:,:]

        vector = torch.cat(enc_prev.unbind(dim=1), dim=1)

        # + trans output
        output=torch.tensor(output_3days_softmax, dtype=torch.float32)
        vector_trans = torch.cat(output.unbind(dim=1), dim=1)
        conc_enc_out= torch.cat((vector,  vector_trans), dim=1)
        

        return conc_enc_out


def train_classifier(dataloader_train_sub,dataloader_val_sub,max_seq_len,prev_days,learning_rate,d_model,num_epochs,trans_model, clas_model):
        
  
    # Define your model and optimizer
    transformer_model=trans_model
    classification_layer = clas_model
    criterion = nn.CrossEntropyLoss()  # Define your desired loss function
    optimizer = torch.optim.Adam(classification_layer.parameters(), lr=learning_rate)
    transformer_model.eval()

    # Train model
    train_loss=[]
    val_loss=[]

    # Train your model
    for epoch in range(num_epochs):
        epoch_train_loss = 0.0
        epoch_val_loss=0.0

        for  i, data in enumerate(dataloader_train_sub):
            
            en_input=data[0]
            dec_input=data[1]
            targets=data[2]
            label=data[3]
        

            with torch.no_grad():

                batch_size, input_seq_len, input_dim = en_input.size()
                x=en_input
                x = x.to(transformer_model.input_embedding.weight.dtype) 
                x = transformer_model.input_embedding(x)

                pos_embed = transformers.positional_encoding(max_seq_len, d_model,batch_size)

                pos_embed_enc=pos_embed[:,:input_seq_len,:]
                x = x + pos_embed_enc
                x = x.transpose(0, 1)
                encoded_output = transformer_model.encoder(x)
                encoded_output = encoded_output.transpose(0, 1)

            encoded_output=encoded_output[:,-prev_days:,:] # take 10 decoder states
            encoded_output = torch.cat(encoded_output.unbind(dim=1), dim=1)
            classification_output = classification_layer(encoded_output) # take the last encoder state 
            #softmax_output = F.softmax(classification_output, dim=1)

            target = label.long()

            loss = criterion(classification_output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        train_loss.append(epoch_train_loss / len(dataloader_train_sub))

        with torch.no_grad():

            for i, data  in enumerate(dataloader_val_sub):

                    val_inputs=data[0]
                    val_dec_input=data[1]
                    val_targets=data[2]
                    val_labels=data[3]

                    with torch.no_grad():

                        batch_size, input_seq_len, input_dim = val_inputs.size()
                        x=val_inputs
                        x = x.to(transformer_model.input_embedding.weight.dtype) 
                        x = transformer_model.input_embedding(x)

                        pos_embed = transformers.positional_encoding(max_seq_len, d_model,batch_size)

                        pos_embed_enc=pos_embed[:,:input_seq_len,:]
                        x = x + pos_embed_enc
                        x = x.transpose(0, 1)
                        encoded_output = transformer_model.encoder(x)
                        encoded_output = encoded_output.transpose(0, 1)

                    encoded_output = encoded_output[:,-prev_days:,:] 
                    encoded_output = torch.cat(encoded_output.unbind(dim=1), dim=1)
                    classification_output = classification_layer(encoded_output) # take the last encoder state 
                    #softmax_output = F.softmax(classification_output, dim=1)

                    target = val_labels.long()

                    loss = criterion(classification_output, target)

                    epoch_val_loss += loss.item()

        val_loss.append(epoch_val_loss / len(dataloader_val_sub))
                

        if epoch %5==0:
            print('Epoch {}: train loss = {}'.format(epoch, train_loss[-1]))
            print('Epoch {}: val loss = {}'.format(epoch, val_loss[-1]))

    return classification_layer,train_loss,val_loss

def confusion_matrix_thresholds(y_val,val_multi,y_score_test,target_names=['Negative', 'Neutral', 'Positive'],threshold_list=[0.3,0.5,0.7],show_thresholds=False,show_roc=False):

    # Calculate ROC curves and ROC AUC scores for each class in training data
    fprs = []
    tprs = []
    roc_aucs = []
    thresholds = []
    for class_idx in range(val_multi.shape[1]):
        fpr, tpr, threshold = roc_curve(val_multi[:, class_idx], y_score_test[:, class_idx])
        roc_auc = roc_auc_score(val_multi[:, class_idx], y_score_test[:, class_idx])
        fprs.append(fpr)
        tprs.append(tpr)
        roc_aucs.append(roc_auc)
        thresholds.append(threshold)

    if show_thresholds:
   
        common_timeline = np.linspace(0, 1, 100)  # Adjust the time range and resolution as needed

        # Example vectors with values only (no time information)
    
        vector1_values = thresholds[0]
        vector2_values = thresholds[1]
        vector3_values = thresholds[2]

        # Interpolate values onto the common timeline using linear interpolation
        interp_vector1 = np.interp(common_timeline, np.linspace(0, 1, len(vector1_values)), vector1_values)
        interp_vector2 = np.interp(common_timeline, np.linspace(0, 1, len(vector2_values)), vector2_values)
        interp_vector3 = np.interp(common_timeline, np.linspace(0, 1, len(vector3_values)), vector3_values)

        # Plot the interpolated values
        plt.figure(figsize=(10, 6))
        plt.plot(common_timeline, interp_vector1, label='Vector 1')
        plt.plot(common_timeline, interp_vector2, label='Vector 2')
        plt.plot(common_timeline, interp_vector3, label='Vector 3')

        # Customize the plot
        plt.xlabel('Time (proxy)')
        plt.ylabel('Value')
        plt.title('Interpolated Vectors')
        plt.legend()
        plt.grid(True)

        # Show the plot
        plt.show()


    # Plot ROC curves for each class
    if show_roc:
        plt.figure(figsize=(8, 6))
        for class_idx in range(val_multi.shape[1]):
            plt.plot(fprs[class_idx], tprs[class_idx], lw=2, label=f'Class {class_idx} ROC Curve (AUC = {roc_aucs[class_idx]:.2f})')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc='lower right')

    

    # For each threshold, classify the samples and compute the confusion matrix for each class separately
    for threshold in threshold_list:
        y_pred_tr_threshold = (y_score_test >= threshold).astype(int)
        
        # Compute classification report for each class
        class_reports = []
        for class_idx in range(val_multi.shape[1]):
            class_report = classification_report(val_multi[:, class_idx], y_pred_tr_threshold[:, class_idx])
            class_reports.append(class_report)
            #cm = confusion_matrix(val_multi[:, class_idx], y_pred_tr_threshold[:, class_idx])
            #confusion_matrices.append(cm)
        
        # Print or process class-specific classification reports
        # (e.g., precision, recall, F1-score for each class)
        #for class_idx, class_report in enumerate(class_reports):
        #   print(f"Class {class_idx} Classification Report at threshold {threshold}:\n{class_report}\n")

        y_pred_tr_threshold = np.argmax(y_pred_tr_threshold, axis=1)
        cm_test = confusion_matrix(y_val, y_pred_tr_threshold)

        # Training set
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
        plt.title("Confusion Matrix - Test Set (Threshold: "+str(threshold))
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.show()

