import sys
from pathlib import Path
import os
import time
from tqdm import tqdm
from models.patch_autoencoder import ImageEncoder
from torch.utils.data import DataLoader
from data.dataset_images import Images3DDataset
import torch
import torch.nn.functional as F
import torch.nn as nn
from utils.maple_utils import load_yaml_dict
import numpy as np
import csv 
import pandas as pd

def train_patch_autoencoder(train_dataloader:DataLoader, val_dataloader:DataLoader, parameters:dict):
    """
    Trains the image patch encoder.

    Args:
        train_dataloader(Dataloader)
        val_dataloader (Dataloader)
        parameters (dict)

    """
    num_epochs = parameters['num_epochs']
    lr =  parameters['lr']
    wd = parameters['wd']
    final_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'finalModel_{num_epochs}_Epochs_size_patch_encoder.model')
    best_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'bestModel_{num_epochs}_Epochs_size_patch_encoder.model')

    min_valid_loss = np.infty
    scaler = torch.cuda.amp.GradScaler() 


    model = ImageEncoder()
    optimizer = torch.optim.Adam(model.parameters(),lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    criterion = nn.MSELoss()

    for epoch in range(num_epochs):
        train_loss = []
        val_loss = []  
        start_time = time.time()
        model.train()
        for image, seg_ca, seg_hc in tqdm(train_dataloader):
            all_reconstructed_ca = []
            all_reconstructed_aorta_tp = []
            all_reconstructed_myo = []
            all_patches_ca = []
            all_patches_aorta_tp = []
            all_patches_myo = []
            for i in range(image.shape[0]):
                single_img = image[i,::,::,::,::].unsqueeze(0)
                single_seg_ca = seg_ca[i,::,::,::,::].unsqueeze(0)
                single_seg_hc = seg_hc[i,::,::,::,::].unsqueeze(0)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=True):
                    z_ca, z_aorta_tp, z_myo, recons_ca, recons_aorta_tp, recons_myo, patches_ca, patches_aorta_tp, patches_myo = model(single_img, single_seg_ca, single_seg_hc, True)
                    all_reconstructed_ca.append(recons_ca)   # num_patches x 1 x ps x ps x ps
                    all_patches_ca.append(patches_ca)
                    all_reconstructed_aorta_tp.append(recons_aorta_tp)
                    all_patches_aorta_tp.append(patches_aorta_tp)
                    all_reconstructed_myo.append(recons_myo)
                    all_patches_myo.append(patches_myo)
            
            all_reconstructed_ca = torch.cat(all_reconstructed_ca, dim=0)
            all_patches_ca = torch.cat(all_patches_ca, dim=0)
            all_patches_aorta_tp = torch.cat(all_patches_aorta_tp, dim=0)
            all_reconstructed_aorta_tp = torch.cat(all_reconstructed_aorta_tp, dim=0)
            all_patches_myo = torch.cat(all_patches_myo, dim=0)
            all_reconstructed_myo = torch.cat(all_reconstructed_myo, dim=0)
            print(all_patches_ca.shape, all_reconstructed_ca.shape)
            loss_recon_ca = criterion(all_reconstructed_ca.float().to(device), all_patches_ca.float().to(device))
            loss_recon_aorta_tp = criterion(all_reconstructed_aorta_tp.float().to(device), all_patches_aorta_tp.float().to(device))
            loss_recon_myo = criterion(all_reconstructed_myo.float().to(device), all_patches_myo.float().to(device))
            loss = (loss_recon_ca + loss_recon_aorta_tp + loss_recon_myo)/3
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss.append(loss.item())

        lr = optimizer.param_groups[0]['lr']
        scheduler.step()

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
            for image, seg_ca, seg_hc in tqdm(val_dataloader):
                all_reconstructed_ca = []
                all_reconstructed_chamb = []
                all_reconstructed_aorta_tp = []
                all_reconstructed_myo = []
                all_patches_ca = []
                all_patches_chamb = []
                all_patches_aorta_tp = []
                all_patches_myo = []
                for i in range(image.shape[0]):
                    single_img = image[i,::,::,::,::].unsqueeze(0)
                    single_seg_ca = seg_ca[i,::,::,::,::].unsqueeze(0)
                    single_seg_hc = seg_hc[i,::,::,::,::].unsqueeze(0)
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast(enabled=True):
                        z_ca, z_aorta_tp, z_myo, recons_ca, recons_aorta_tp, recons_myo, patches_ca, patches_aorta_tp, patches_myo = model(single_img, single_seg_ca, single_seg_hc, False)
                        all_reconstructed_ca.append(recons_ca)   # num_patches x 1 x ps x ps x ps
                        all_patches_ca.append(patches_ca)
                        all_reconstructed_aorta_tp.append(recons_aorta_tp)
                        all_patches_aorta_tp.append(patches_aorta_tp)
                        all_reconstructed_myo.append(recons_myo)
                        all_patches_myo.append(patches_myo)
                all_reconstructed_ca = torch.cat(all_reconstructed_ca, dim=0)
                all_patches_ca = torch.cat(all_patches_ca, dim=0)
                all_patches_aorta_tp = torch.cat(all_patches_aorta_tp, dim=0)
                all_reconstructed_aorta_tp = torch.cat(all_reconstructed_aorta_tp, dim=0)
                all_patches_myo = torch.cat(all_patches_myo, dim=0)
                all_reconstructed_myo = torch.cat(all_reconstructed_myo, dim=0)
                loss_recon_ca = criterion(all_reconstructed_ca.float().to(device), all_patches_ca.float().to(device))
                loss_recon_aorta_tp = criterion(all_reconstructed_aorta_tp.float().to(device), all_patches_aorta_tp.float().to(device))
                loss_recon_myo = criterion(all_reconstructed_myo.float().to(device), all_patches_myo.float().to(device))
                loss = (loss_recon_ca + loss_recon_aorta_tp + loss_recon_myo)/3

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
        elif (np.mean(val_loss) < min_valid_loss):
            print('saved new model')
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
        
        end_time = time.time()
        print('Epoch %03d, time for epoch: %3.2f' %(epoch, end_time-start_time))
        print('loss %2.4f, validation loss %2.4f' 
              %(mean_train_loss, mean_val_loss)) 

 
