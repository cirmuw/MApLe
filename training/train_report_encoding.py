import sys
from pathlib import Path
import os
import time
from tqdm import tqdm
from utils.utilities import load_yaml_dict
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models import bert_subcluster

def train_report_encoder(train_dataloader:DataLoader, val_dataloader:DataLoader, parameters:dict):
    """
    Trains the report sentence encoder.

    Args:
        train_dataloader(Dataloader)
        val_dataloader (Dataloader)
        parameters (dict)

    """
    writer_dict = {'epoch': [],
                'loss_train': [],
                'loss_val': [],
                'lr': []}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = bert_subcluster.ClusterEmbedding()
    model.encoder = bert_model

    num_epochs = parameters['num_epochs']
    lr = parameters['num_epochs'] 
    wd = parameters['wd']
    final_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'finalModel_{num_epochs}_Epochs_size_lr{lr}_bert_keywords_sub_concepts.model')
    best_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'bestModel_{num_epochs}_Epochs_size_lr{lr}_bert_keywords_sub_concepts.model')

    min_valid_loss = np.infty
    scaler = torch.cuda.amp.GradScaler()  

    optimizer = torch.optim.Adam(model.parameters(),lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        train_loss = []
        val_loss = []  
        start_time = time.time()
        model.train()
        for tokens, attention_mask, sub_label, higher_label in tqdm(train_dataloader):
            optimizer.zero_grad()
            sub_cluster, projected_cls = model(tokens.to(device), attention_mask.to(device),higher_label.to(device))
            loss = criterion(sub_cluster, sub_label.to(device))
            loss.backward()
            optimizer.step()

            train_loss.append(loss.item())
            
        lr = optimizer.param_groups[0]['lr']
        writer_dict['lr'].append(lr)
        scheduler.step(loss)

        if epoch == num_epochs-1:
            state_dict = model.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].cpu()

            torch.save({
                'epoch': epoch,
                'save_dir': final_model_path,
                'state_dict': state_dict,
                'optimizerstate_dict': optimizer.state_dict()},
                final_model_path)


        model.eval()
        with torch.no_grad():
            for tokens, attention_mask, sub_label, higher_label in tqdm(val_dataloader):
                sub_cluster, projected_cls = model(tokens.to(device), attention_mask.to(device),higher_label.to(device))
                loss = criterion(sub_cluster, sub_label.to(device))
                loss = loss_sub + loss_higher
                    
                val_loss.append(loss.item())

        if epoch == 0:
            min_valid_loss = np.mean(val_loss)
            state_dict = model.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].cpu()

            torch.save({
                'epoch': epoch,
                'save_dir': best_model_path,
                'state_dict': state_dict,
                'optimizer_state_dict': optimizer.state_dict()},
                best_model_path)
        elif np.mean(val_loss) < min_valid_loss:
            min_valid_loss = np.mean(val_loss)
            state_dict = model.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].cpu()
        
            torch.save({
                'epoch': epoch,
                'save_dir': best_model_path,
                'state_dict': state_dict,
                'optimizer_state_dict': optimizer.state_dict()},
                best_model_path)
            
        mean_train_loss = np.mean(train_loss)
        mean_val_loss = np.mean(val_loss)

        writer_dict['epoch'].append(epoch)
        writer_dict['loss_train'].append(mean_train_loss)
        writer_dict['loss_val'].append(mean_val_loss)
        
        
        end_time = time.time()
        print('Epoch %03d, time for epoch: %3.2f' %(epoch, end_time-start_time))
        print('loss %2.4f, validation loss %2.4f' 
              %(mean_train_loss, mean_val_loss)) 