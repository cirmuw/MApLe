import sys
from pathlib import Path
import os
import time
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import math
import random


def cross_group_cosine_loss(z: torch.Tensor, sub: torch.Tensor):
    mask0 = sub == 0
    mask1 = sub == 1

    z0 = z[mask0]
    z1 = z[mask1]

    if len(z0) == 0 or len(z1) == 0:
        return torch.tensor(0.0, device=z.device), torch.tensor(0.0, device=z.device), torch.tensor(0.0, device=z.device)

    z0 = F.normalize(z0, p=2, dim=1)
    z1 = F.normalize(z1, p=2, dim=1)

    cos = torch.matmul(z0, z1.T)
    cos_0 = torch.matmul(z0, z0.T)
    cos_1 = torch.matmul(z1,z1.T)

    return cos.mean(), cos_0.mean(), cos_1.mean()


def loss_var(anchors: torch.tensor, higher_labels_var: list, sub_labels_var: list):
    """
    Computes the cross cosine similarity of anchors for every higher label across its sub labels.
    Generates a loss term out of this similarity that minimizes the cross similarity.

    Args:
        anchors (torch.tensor): The vectors where the cross cosine similarity should be minimized.
        higher_labels_var (list): The higher label of every anchor vector.
        sub_labels_var (list): The sub label of every anchor vector.
    
    Returns:
        loss_total (float): The mean cross-cosine loss over every higher label.
    """
    anchors_by_label = {}
    sub_by_label = {}

    for i, higher_label in enumerate(higher_labels_var):
        if higher_label not in anchors_by_label:
            anchors_by_label[higher_label] = []
            sub_by_label[higher_label] = []

        anchors_by_label[higher_label].append(anchors[i])
        sub_by_label[higher_label].append(sub_labels_var[i])

    for key in anchors_by_label:
        anchors_by_label[key] = torch.stack(anchors_by_label[key], dim=0)
        sub_by_label[key] = torch.tensor(sub_by_label[key], device=anchors.device)

    losses = []
    losses_sim0 = []
    losses_sim1 = []

    for label in [2, 3, 9, 11]:
        if label in anchors_by_label:
            z = anchors_by_label[label]
            sub = sub_by_label[label]

            loss, cos_0, cos_1 = cross_group_cosine_loss(z, sub)
            losses.append(loss)
            losses_sim0.append(cos_0)
            losses_sim1.append(cos_1)

    if len(losses) == 0:
        loss_total = torch.tensor(0.0)
    else:
        loss_total = sum(losses) / len(losses)
    if len(losses_sim0) == 0:
        loss_sim0 = torch.tensor(0.0)
    else:
        loss_sim0 = sum(losses_sim0) / len(losses_sim0)
    if len(losses_sim1) == 0:
        loss_sim1 = torch.tensor(0.0)
    else:
        loss_sim1 = sum(losses_sim1) / len(losses_sim1)

    if torch.isnan(loss_total):
        loss_total = torch.tensor(0.0)
    if torch.isnan(loss_sim0):
        loss_sim0 = torch.tensor(0.0)
    if torch.isnan(loss_sim1):
        loss_sim1 = torch.tensor(0.0)

    return loss_total, loss_sim0, loss_sim1


def select_positive(anchor, positives):
    temp = 0.1
    sims = F.cosine_similarity(anchor, positives, dim=1)
    weights = F.softmax(-sims / temp, dim=0)
    idx = torch.multinomial(weights, 1).item()
    return positives[idx, :].unsqueeze(0)

def select_negative(anchor, negatives):
    temp = 0.1
    sims = F.cosine_similarity(anchor, negatives, dim=1)
    weights = F.softmax(sims / temp, dim=0)
    idx = torch.multinomial(weights, 1).item()
    return negatives[idx, :].unsqueeze(0)


def loss_contrastive_triplet(all_embeddings_images, 
                         all_cls_embedding_lower, 
                         all_higher_labels, 
                         all_sub_labels, 
                         codebooks):
    """
    Computes the anchor, positive and negative vector for the given embeddings to calculate the triplet loss.

    Args:
        all_embeddings_images (dict): The embeddings from the current image.
        all_cls_embeddings_lower (list): The embeddings for every sentence in the current report.
        all_higher_labels (list): The higher labels for every sentence in the current report.
        all_sub_labels (list): The sub labels for every sentence in the current report.
        codebooks (dict): The codebook vectors used for the alignment.
    
    Returns:
        anchor (torch.tensor): The anchor for the current sample.
        positive (torch.tensor): The positive for the current sample.
        negative (torch.tensor): The negative for the current sample.
        all_higher_labels_for_var (list): The filtered higher labels for the variance loss calculation.
        all_sub_labels_for_var (list): The filtered sub labels for the variance loss calculation.
    """
    current_image = all_embeddings_images        
    losses_trip = []

    positive = []
    negative = []
    anchor = []
    label_to_dict = {0:'calc', 1:'stenosis', 2:'myo', 3:'aorta_tp'}
    higher_labels_int = [int(t.item()) for t in all_higher_labels]
    sub_labels_int = [int(t.item()) for t in all_sub_labels]
    all_higher_labels_for_var = []
    all_sub_labels_for_var = []
    for i in range(len(higher_labels_int)):
        higher_label = higher_labels_int[i]
        cls_embedding_lower = all_cls_embedding_lower[i,::].unsqueeze(0)
        cls_embedding_lower = F.normalize(cls_embedding_lower, p=2, dim=1)
        sub_label = sub_labels_int[i]
        codebook_0 = codebooks[label_to_dict[higher_label]][0]
        codebook_1 = codebooks[label_to_dict[higher_label]][1]
        codebook_0_norm = F.normalize(codebook_0, p=2, dim=1)  
        codebook_1_norm = F.normalize(codebook_1, p=2, dim=1) 
        sim = F.cosine_similarity(codebook_0_norm,codebook_1_norm)

        img_emb = current_image[label_to_dict[higher_label]]      
        norm_img_emb = F.normalize(img_emb, p=2, dim=1)
        all_higher_labels_for_var.append(higher_label)              
        if sub_label == 1:
            for i in range(norm_img_emb.shape[0]):
                selected_img_embd = norm_img_emb
                anchor.append(selected_img_embd)
                curr_positive = select_positive(selected_img_embd, codebook_1_norm)
                curr_negative = select_negative(selected_img_embd, codebook_0_norm)
                positive.append(curr_positive)
                negative.append(curr_negative)
                all_sub_labels_for_var.append(1)
        else:
            for i in range(norm_img_emb.shape[0]):
                selected_img_embd = norm_img_emb
                anchor.append(selected_img_embd)
                curr_positive = select_positive(selected_img_embd, codebook_0_norm)
                curr_negative = select_negative(selected_img_embd, codebook_1_norm)
                positive.append(curr_positive)
                negative.append(curr_negative)
                all_sub_labels_for_var.append(0)

    if len(anchor) > 0:
        anchor = torch.cat(anchor, dim=0)
        positive = torch.cat(positive, dim=0)
        negative = torch.cat(negative, dim=0)
        return anchor, positive, negative, all_higher_labels_for_var, all_sub_labels_for_var
    else:
        return None, None, None, None, None


