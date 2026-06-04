import torch
import torch.nn as nn
import numpy as np
import time
import math
from matplotlib import pyplot

import joblib
import pandas as pd
import multiprocessing as mp

#from dask_cuda import LocalCUDACluster
#from dask.distributed import Client

# Create a CUDA cluster with specific GPU devices
#cluster = LocalCUDACluster(CUDA_VISIBLE_DEVICES='1')  # Specify the GPU devices you want to use
#client = Client(cluster)

#import os 
#os.environ["CUDA_VISIBLE_DEVICES"]='1'

#import dask_ml.model_selection

from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.metrics import classification_report


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup_paths
module_path = setup_paths.module_path
torch.manual_seed(0)
np.random.seed(0)
calculate_loss_over_all_values = False


#from Transformer_timeseries.basic_functions import dataloaders, metrics_plots,transformers,classification_func
from sklearn.metrics import accuracy_score, roc_auc_score

### Load imputed daily summaries

#X_train= np.load(module_path+'/data/train_val_sets/X_train_class_31prev_balanced.npy')
#y_train=np.load(module_path+'/data/train_val_sets/y_train_class_31prev_balanced.npy')
#X_val = np.load(module_path+'/data/train_val_sets/X_val_class_31prev_balanced.npy')
#y_val=np.load(module_path+'/data/train_val_sets/y_val_class_31prev_balanced.npy')

data_type='real_data'
# CLASSIFIER VARIABLES
n_days=7
classifier='xgb'
balance_classes=True
over_sampling=False


if data_type=='hidden':
    
    X_train=np.load(module_path+'/data/train_val_sets/X_train0.8_valence_TopTrans.npy')
    y_train=np.load(module_path+'/data/train_val_sets/y_train0.8_valence_TopTrans.npy')
    X_val=np.load(module_path+'/data/train_val_sets/X_val0.8_valence_TopTrans.npy')
    y_val=np.load(module_path+'/data/train_val_sets/y_val0.8_valence_TopTrans.npy')
    
    classifier_name=str(classifier)+'_model_31_7prev_1aheadd_TopHidden.pkl'
    
elif data_type=='real_data':
    X_train=np.load(module_path+'/data/train_val_sets/X_train0.8_valence_TopTrans_realDataDec.npy')
    y_train=np.load(module_path+'/data/train_val_sets/y_train0.8_valence_TopTrans_realDataDec.npy')
    X_val=np.load(module_path+'/data/train_val_sets/X_val0.8_valence_TopTrans_realDataDec.npy')
    y_val=np.load(module_path+'/data/train_val_sets/y_val0.8_valence_TopTrans_realDataDec.npy')
    
    classifier_name=str(classifier)+'_model_31_7prev_1aheadd_TopReal.pkl'


X_train=X_train[:,-7*n_days:]
X_val=X_val[:,-7*n_days:]

if classifier=='mlp':
        
    param_grid = {
        'hidden_layer_sizes':[(10,10,10),(10,10),(20,20)],
        'activation':['tanh','relu'],
        'learning_rate':['constant','adaptive','invscaling'],
        'solver':['adam','sdg'],
        'alpha':[0.01,0.001,0.0001,0.00001]
    }
    mlp = MLPClassifier(random_state=42,max_iter=10000)
    clf = GridSearchCV(mlp,param_grid, scoring='f1_weighted', n_jobs = -1).fit(X_train, y_train)


if classifier=='rf':
  
    rf = RandomForestClassifier(random_state=42)

    # Define the parameter grid
    
    param_grid = {
    'n_estimators': [5, 10, 20, 50, 100],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2,5, 10],
    'min_samples_leaf': [4, 5, 6,10],
    'max_features': ['auto', 'sqrt', 'log2'],  # Add this back for optimization
    'class_weight': ['balanced']}
    
    #param_grid = {
    #    #'max_features':['sqrt'],
    #    'n_estimators': [5, 10, 20,50,100],
    #    'max_depth': [None, 5, 10,20],
    #    'min_samples_split': [2, 5, 10],
    #    'min_samples_leaf': [ 4,5,6]}

    # Include class_weight='balanced' to handle imbalanced classes
    param_grid = {**param_grid, **{'class_weight': ['balanced']}}

    # Create the GridSearchCV object
    clf = GridSearchCV(rf, param_grid, scoring='f1_weighted', cv=10, n_jobs=-1).fit(X_train, y_train)  # roc_auc f1_weighted
    best_params = clf.best_params_
    print("Best Parameters:", best_params)
   
if classifier=='svc':
# Define parameter grid
    svc = SVC(probability=True)
    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': [0.001, 0.01, 0.1, 1]
    }

    # Perform grid search with cross-validation
    clf = GridSearchCV(svc, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    clf.fit(X_train, y_train)

if classifier=='xgb':
# Define XGBoost classifier
    xgb = xgb.XGBClassifier()

    # Define parameter grid for GridSearchCV
    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.1, 0.01, 0.001],
        'n_estimators': [100, 200, 300],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
    }

    # Perform cross-validation with GridSearchCV
    clf = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1,pre_dispatch='n_jobs')
    clf.fit(X_train, y_train)
    
    
# with gpu


if classifier=='svc_gpu':
    # Define SVC classifier
    svc = SVC()

    # Define parameter grid for GridSearchCV
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': [0.001, 0.01, 0.1, 1]
    }

    # Perform grid search with GPU acceleration
    clf = GridSearchCV(svc, param_grid, cv=5, n_jobs=-1, backend='dask')
    clf.fit(X_train, y_train)

    


y_pred_tr = clf.predict(X_train)
y_pred_test = clf.predict(X_val)
    
print(classification_report(y_train, y_pred_tr, zero_division=0))
print(classification_report(y_val, y_pred_test, zero_division=0))


# Save model
joblib.dump(clf.best_estimator_, module_path+'/classification/models/'+classifier_name)
print('classifier trained, name: ',classifier_name)
