import sys
from pathlib import Path
import os
import time
import torch
import torch.nn as nn
import numpy as np
from models.maple_fusion_model import FuseImagesReports3D
from models.bert_subcluster import ClusterEmbedding
import yaml

def load_yaml_dict(file_path):                                          
    """
    Loads a YAML file containing a dictionary.

    Args:
        file_path (str): Path to the JSON file.

    Returns:
        dict: Dictionary loaded from the JSON file.
    """
    with open(file_path, "r") as file:
        dictionary = yaml.safe_load(file)
    return dictionary


def load_codebook_vectors(path_codebook:str):
    """
    Loads pre-saved codebook vectors.
    The returned dictionary has the keys: 'calc', 'stenosis', 'myo' and 'aorta_tp', corresponding to the clinical findings.
    Each finding has two states (0 and 1) for which codebook vectors are saved.

    Args:
        path_codebook: The path to the codebook vectors saved as .pt file.
    
    Returns:
        codebooks (dict): A dict with codebook vector dicts for every finding, split into states.
    """
    codebooks = torch.load(path_codebook)

    return codebooks

def load_model_weights(path_model:str):
    """
    Loads pre-trained model.

    Args:
        path_model: The path to the model weights.
    
    Returns:
        model (FuseImagesReports3D): The pre-trained maple model.
    """
    model = FuseImagesReports3D()
    checkpoint = torch.load(path_model)
    model.load_state_dict(checkpoint['state_dict'])

    return model

def select_k_codebook_pairs(embeddings_0, embeddings_1, k=40):
    """
    Selects k codebook pairs for two groups of embeddings so that the codebook vectors of different groups are maximal dissimilar.

    Args:
        embeddings_0 (torch.tensor): Embeddings of group 0 (negative state).
        embeddings_1 (torch.tensor): Embeddings of group 1 (positive state).
        k (int): Number of codebook vectors that should be extracted for every group.
    
    Returns:
        codebook_0 (torch.tensor): The codebook vectors for group 0.
        codebook_1 (torch.tensor): The codebook vectors for group 1.
    """
    emb0_norm = F.normalize(embeddings_0, p=2, dim=1)
    emb1_norm = F.normalize(embeddings_1, p=2, dim=1)

    similarities = F.cosine_similarity(
        emb0_norm.unsqueeze(1),
        emb1_norm.unsqueeze(0),
        dim=2
    )
    distances = 1 - similarities  

    max_idx = distances.argmax()
    i0, i1 = divmod(max_idx.item(), distances.size(1))

    dists0 = torch.cdist(embeddings_0[i0].unsqueeze(0), embeddings_0, p=2).squeeze(0)
    mask0 = torch.arange(len(dists0), device=dists0.device) != i0
    _, nn_idx0 = torch.topk(dists0[mask0], k=k-1, largest=False)
    all_indices0 = torch.arange(len(dists0), device=dists0.device)[mask0]
    nn_idx0 = all_indices0[nn_idx0]
    nn_idx0 = torch.cat([torch.tensor([i0], device=nn_idx0.device), nn_idx0])

    dists1 = torch.cdist(embeddings_1[i1].unsqueeze(0), embeddings_1, p=2).squeeze(0)
    mask1 = torch.arange(len(dists1), device=dists1.device) != i1
    _, nn_idx1 = torch.topk(dists1[mask1], k=k-1, largest=False)
    all_indices1 = torch.arange(len(dists1), device=dists1.device)[mask1]
    nn_idx1 = all_indices1[nn_idx1]
    nn_idx1 = torch.cat([torch.tensor([i1], device=nn_idx1.device), nn_idx1])

    codebook_0 = embeddings_0[nn_idx0]
    codebook_1 = embeddings_1[nn_idx1]

    return codebook_0, codebook_1

def get_codebook_vectors(reports_dataloader, report_encoding):
    """
    Computes codebook vectors for a given report dataloader and report encoder.

    Args:
        reports_dataloader (Dataloader): The dataloader of the reports from which codebook vectors should be generated.
        report_encoding (bert_subcluster): The encoder for sentences from reports.
    
    Returns:
        codebooks (dict): A dict with codebook vectors dicts for every finding, split into states.
    """
    cls_embeddings_0 = {0:[], 1:[]}
    cls_embeddings_1 = {0:[], 1:[]}
    cls_embeddings_2 = {0:[], 1:[]}
    cls_embeddings_3 = {0:[], 1:[]}

    codebook_0 = {}
    codebook_1 = {}
    codebook_2 = {}
    codebook_3 = {}


    report_encoding.to('cuda')
    for tokens, attention_mask, sub_label_gt, higher_label_gt in tqdm(reports_dataloader):
        with torch.no_grad():
            tokens = tokens.squeeze(1)
            attention_mask = attention_mask.squeeze(1)
            sub_cluster, projected_cls = report_encoding(tokens.to('cuda'), attention_mask.to('cuda'), higher_label_gt)
            if higher_label_gt == 0:
                if sub_cluster == 0:
                    cls_embeddings_0[0].append(projected_cls)
                else:
                    cls_embeddings_0[1].append(projected_cls)
            elif higher_label_gt == 1:
                if sub_cluster == 0:
                    cls_embeddings_1[0].append(projected_cls)
                else:
                    cls_embeddings_1[1].append(projected_cls)
            elif higher_label_gt == 2:
                if  sub_cluster == 0:
                    cls_embeddings_2[0].append(projected_cls)
                else:
                    cls_embeddings_2[1].append(projected_cls)
            elif higher_label_gt == 3:
                if sub_cluster == 0:
                    cls_embeddings_3[0].append(projected_cls)
                else:
                    cls_embeddings_3[1].append(projected_cls)

    emb0 = torch.cat(cls_embeddings_0[0], dim=0) 
    emb1 = torch.cat(cls_embeddings_0[1], dim=0)
    emb0_norm = F.normalize(emb0, p=2, dim=1)
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    similarities = F.cosine_similarity(
        emb0_norm.unsqueeze(1),  
        emb1_norm.unsqueeze(0),  
        dim=2
    )   
    min_val = similarities.min()
    codebook_0[0], codebook_0[1] = select_k_codebook_pairs(emb0, emb1, k=40)

    emb0 = torch.cat(cls_embeddings_1[0], dim=0) 
    emb1 = torch.cat(cls_embeddings_1[1], dim=0)
    emb0_norm = F.normalize(emb0, p=2, dim=1)
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    similarities = F.cosine_similarity(
        emb0_norm.unsqueeze(1),  
        emb1_norm.unsqueeze(0), 
        dim=2
    )  
    min_val = similarities.min()
    codebook_1[0], codebook_1[1] = select_k_codebook_pairs(emb0, emb1, k=40)

    emb0 = torch.cat(cls_embeddings_2[0], dim=0) 
    emb1 = torch.cat(cls_embeddings_2[1], dim=0)
    emb0_norm = F.normalize(emb0, p=2, dim=1)
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    similarities = F.cosine_similarity(
        emb0_norm.unsqueeze(1), 
        emb1_norm.unsqueeze(0),  
        dim=2
    )  
    min_val = similarities.min()
    codebook_2[0], codebook_2[1] = select_k_codebook_pairs(emb0, emb1, k=40)

    emb0 = torch.cat(cls_embeddings_3[0], dim=0) 
    emb1 = torch.cat(cls_embeddings_3[1], dim=0)
    emb0_norm = F.normalize(emb0, p=2, dim=1)
    emb1_norm = F.normalize(emb1, p=2, dim=1)
    similarities = F.cosine_similarity(
        emb0_norm.unsqueeze(1),  
        emb1_norm.unsqueeze(0),  
        dim=2
    )   
    min_val = similarities.min()
    codebook_3[0], codebook_3[1] = select_k_codebook_pairs(emb0, emb1, k=40)


    codebooks = {}
    codebooks['calc'] = codebook_0
    codebooks['stenosis'] = codebook_1
    codebooks['myo'] = codebook_2
    codebooks['aorta_tp'] = codebook_3

    return codebooks
