import sys
from pathlib import Path
import os
import time
from tqdm import tqdm
from models.patch_autoencoder import ImageEncoder
from models import maple_fusion_model
from models import bert_subcluster
from models import bert_subcluster
from utils.maple_utils import load_yaml_dict
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
import torch
from loss import maple_loss
from data.dataset_maple import ReportsImages3DDataset
import numpy as np

def train_fusion_model(train_dataloader:DataLoader, val_dataloader:DataLoader, path_codebooks:str, path_autoencoder:str, path_report_encoder:str, parameters:dict):
    """
    Trains the image-report alignment model.

    Args:
        train_dataloader(Dataloader)
        val_dataloader (Dataloader)
        path_codebooks (str): The path to the saved codebook vectors (.pt file)
        path_autoencoder (str): The path to the pre-trained image patch encoder
        path_report_encoder (str): The path to the pre-trained report sentence encoder
        parameters (dict)
    """

    num_epochs = parameters['num_epochs']
    lr = parameters['lr']
    wd = parameters['wd']
    final_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'finalModel_{num_epochs}_Epochs_size_maple.model')
    best_model_path = os.path.join(os.path.dirname(os.path.realpath('__file__')),f'bestModel_{num_epochs}_Epochs_size_maple.model') 

    min_valid_loss = np.infty
    scaler = torch.cuda.amp.GradScaler(growth_interval=200)  

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    bert_model = bert_subcluster.ClusterEmbedding()
    checkpoint = torch.load(path_report_encoder)
    bert_model.load_state_dict(checkpoint['state_dict'])

    autoencoder = ImageEncoder()
    checkpoint = torch.load(path_autoencoder)
    state_dict = checkpoint['state_dict']
    autoencoder.load_state_dict(state_dict)

    codebooks = torch.load(path_codebooks)
    model = maple_fusion_model.FuseImagesReports3D()
    model.reports_encoding = bert_model
    model.image_encoding = autoencoder

    optimizer = torch.optim.Adam(model.parameters(),lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    model = model.to(device)

    alpha = parameters['alpha']     
    beta  = parameters['beta']
    for epoch in range(num_epochs):
        train_loss = []
        val_loss = []  
        start_time = time.time()
        model.train()
        for image, seg_ca, seg_hc, tokens_report, attn_mask_report, higher_labels in tqdm(train_dataloader):
            all_anchor = []
            all_positive = []
            all_negative = []
            all_higher_labels_for_var = []
            all_sub_labels_for_var = []
            all_loss_sim = []
            optimizer.zero_grad()
            for i in range(image.shape[0]):
                single_img = image[i,::,::,::,::].unsqueeze(0)
                single_seg_ca = seg_ca[i,::,::,::,::].unsqueeze(0)
                single_seg_hc = seg_hc[i,::,::,::,::].unsqueeze(0)
                single_tokens_report = tokens_report[i,::,::]
                single_attn_mask_report = attn_mask_report[i,::,::]
                single_higher_labels = higher_labels[i,::]
                with torch.cuda.amp.autocast(enabled=True):
                    all_embeddings_images, all_cls_embedding_lower, all_higher_labels, all_sub_labels = model(single_higher_labels, single_img, single_seg_ca, single_seg_hc, single_tokens_report, single_attn_mask_report, codebooks, True)
                    if all_embeddings_images is not None:
                        anchor, positive, negative, higher_labels_for_var, sub_labels_for_var = maple_loss.loss_contrastive_triplet(all_embeddings_images=all_embeddings_images,  all_cls_embedding_lower=all_cls_embedding_lower, all_higher_labels=all_higher_labels, all_sub_labels=all_sub_labels, codebooks=codebooks)
                        if anchor is not None:
                            all_anchor.append(anchor)
                            all_positive.append(positive)
                            all_negative.append(negative)
                            all_higher_labels_for_var.extend(higher_labels_for_var)
                            all_sub_labels_for_var.extend(sub_labels_for_var)
            all_anchor = torch.cat(all_anchor,dim=0)
            all_positive = torch.cat(all_positive,dim=0)
            all_negative = torch.cat(all_negative,dim=0)
            loss_contrastive = F.triplet_margin_with_distance_loss(
                anchor=all_anchor,
                positive=all_positive,
                negative=all_negative,
                margin=0.5,
                distance_function=lambda x, y: 1.0 - nn.functional.cosine_similarity(x, y, dim=1),
                reduction='mean'
            )
            cos_sim_loss, cos_sim0_loss, cos_sim1_loss = maple_loss.loss_var(anchors=all_anchor, higher_labels_var=all_higher_labels_for_var, sub_labels_var=all_sub_labels_for_var)
            loss_batch = (alpha * loss_contrastive) + (beta * cos_sim_loss)
            loss_batch = loss_batch.float()
            scaler.scale(loss_batch).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss.append(loss_batch.item())
            
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        model.eval()
        with torch.no_grad():
            for image, seg_ca, seg_hc, tokens_report, attn_mask_report, higher_labels in tqdm(val_dataloader):
                all_anchor = []
                all_positive = []
                all_negative = []
                all_higher_labels_for_var = []
                all_sub_labels_for_var = []
                all_loss_sim = []
                for i in range(image.shape[0]):
                    single_img = image[i,::,::,::].unsqueeze(0)
                    single_seg_ca = seg_ca[i,::,::,::,::].unsqueeze(0)
                    single_seg_hc = seg_hc[i,::,::,::,::].unsqueeze(0)
                    single_tokens_report = tokens_report[i,::,::]
                    single_attn_mask_report = attn_mask_report[i,::,::]
                    single_higher_labels = higher_labels[i,::]
                    optimizer.zero_grad()
                    with torch.cuda.amp.autocast(enabled=True):
                        all_embeddings_images, all_cls_embedding_lower, all_higher_labels, all_sub_labels = model(single_higher_labels, single_img, single_seg_ca, single_seg_hc, single_tokens_report, single_attn_mask_report, codebooks, False)
                        if all_embeddings_images is not None:
                            anchor, positive, negative, higher_labels_for_var, sub_labels_for_var = maple_loss.loss_contrastive_triplet(all_embeddings_images=all_embeddings_images,  all_cls_embedding_lower=all_cls_embedding_lower, all_higher_labels=all_higher_labels, all_sub_labels=all_sub_labels, codebooks=codebooks)
                            if anchor is not None:
                                all_anchor.append(anchor)
                                all_positive.append(positive)
                                all_negative.append(negative)
                                all_higher_labels_for_var.extend(higher_labels_for_var)
                                all_sub_labels_for_var.extend(sub_labels_for_var)
                all_anchor = torch.cat(all_anchor,dim=0)
                all_positive = torch.cat(all_positive,dim=0)
                all_negative = torch.cat(all_negative,dim=0)
                loss_contrastive = F.triplet_margin_with_distance_loss(
                    anchor=all_anchor,
                    positive=all_positive,
                    negative=all_negative,
                    margin=0.5,
                    distance_function=lambda x, y: 1.0 - nn.functional.cosine_similarity(x, y, dim=1),
                    reduction='mean'
                )
                cos_sim_loss, cos_sim0_loss, cos_sim1_loss = maple_loss.loss_var(anchors=all_anchor, higher_labels_var=all_higher_labels_for_var, sub_labels_var=all_sub_labels_for_var)
                loss_batch = (alpha * loss_contrastive) + (beta * cos_sim_loss)
                val_loss.append(loss_batch.item())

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
        elif epoch == num_epochs - 1:
            state_dict = model.state_dict()
            for key in state_dict.keys():
                state_dict[key] = state_dict[key].cpu()

            torch.save({
                'epoch': epoch,
                'save_dir': final_model_path,
                'state_dict': state_dict,
                'optimizer_state_dict': optimizer.state_dict()},
                final_model_path)

        mean_train_loss = np.mean(train_loss)
        mean_val_loss = np.mean(val_loss)
        
        end_time = time.time()
        print('Epoch %03d, time for epoch: %3.2f' %(epoch, end_time-start_time))
        print('loss %2.4f, validation loss %2.4f' 
              %(mean_train_loss, mean_val_loss))  



