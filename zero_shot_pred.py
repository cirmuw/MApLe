import sys
from pathlib import Path
import os
import time
from tqdm import tqdm
from models.maple_fusion_model import FuseImagesReports3D
import torch
import torch.nn.functional as F
import torch.nn as nn
from sklearn.metrics.pairwise import cosine_similarity

def predict(image:torch.tensor, seg_ca:torch.tensor, seg_hc: torch.tensor, model:FuseImagesReports3D, codebooks:dict):
    """
    Predicts calcification, stenosis, abnormal myocardium and dilated aorta/tp for a given image.

    Args:
        image (torch.tensor): The image for which the prediction should be computed. Should have the shape 1 x 1 x H x W x D.
        seg_ca (torch.tensor): The coronary arteries segmentation of the image.
        seg_hc (torch.tensor): The heartchambers segmentation of the image.
        model (FuseImagesReports3D): The pre-trained alignment model.
        codebooks (dict): The codebook vectors for the zero-shot prediction

    
    Returns:
        pred (dict): The prediction for all for tasks.
    """
    pred = {}
    model.eval()
    model.to('cuda')
    with torch.no_grad():
        z_ca, recon_ca, patches_ca, z_aorta_tp, recon_aorta_tp, patches_aorta_tp, z_myo, recon_myo, patches_myo = model.image_encoding(image, seg_ca, seg_hc, False)    
        calc_proj = model.calc_projection(z_ca.unsqueeze(0).to('cuda'))
        sten_proj = model.stenosis_projection(z_ca.unsqueeze(0).to('cuda'))
        myo_proj = model.myo_projection(z_myo.unsqueeze(0).to('cuda'))
        aorta_tp_proj = model.aorta_tp_projection(z_aorta_tp.unsqueeze(0).to('cuda'))

        calc_embd_norm = F.normalize(calc_proj, p=2, dim=1) # 1x768
        curr_codebooks = codebooks['calc']
        codebook_1 = curr_codebooks[1]
        codebook_0 = curr_codebooks[0]
        codebook_1 = F.normalize(codebook_1, p=2, dim=1) 
        codebook_0 = F.normalize(codebook_0, p=2, dim=1) 
        sims_0 = F.cosine_similarity(codebook_0.unsqueeze(1), calc_embd_norm.unsqueeze(0), dim=-1)
        sims_1 = F.cosine_similarity(codebook_1.unsqueeze(1), calc_embd_norm.unsqueeze(0), dim=-1)
        max_0, idx_0 = torch.max(sims_0, dim=0)
        max_1, idx_1 = torch.max(sims_1, dim=0)
        if max_0 > max_1:
            pred['calc'] = 0
        else:
            pred['calc'] = 1

        stenosis_embd_norm = F.normalize(sten_proj, p=2, dim=1) # 1x768
        curr_codebooks = codebooks['stenosis']
        codebook_1 = curr_codebooks[1]
        codebook_0 = curr_codebooks[0]
        codebook_1 = F.normalize(codebook_1, p=2, dim=1) 
        codebook_0 = F.normalize(codebook_0, p=2, dim=1) 
        sims_0 = F.cosine_similarity(codebook_0.unsqueeze(1), stenosis_embd_norm.unsqueeze(0), dim=-1)
        sims_1 = F.cosine_similarity(codebook_1.unsqueeze(1), stenosis_embd_norm.unsqueeze(0), dim=-1)
        max_0, idx_0 = torch.max(sims_0, dim=0)
        max_1, idx_1 = torch.max(sims_1, dim=0)
        if max_0 > max_1:
            pred['stenosis'] = 0
        else:
            pred['stenosis'] = 1

        myo_embd_norm = F.normalize(myo_proj, p=2, dim=1) # 1x768
        curr_codebooks = codebooks['myo']
        codebook_1 = curr_codebooks[1]
        codebook_0 = curr_codebooks[0]
        codebook_1 = F.normalize(codebook_1, p=2, dim=1) 
        codebook_0 = F.normalize(codebook_0, p=2, dim=1) 
        sims_0 = F.cosine_similarity(codebook_0.unsqueeze(1), myo_embd_norm.unsqueeze(0), dim=-1)
        sims_1 = F.cosine_similarity(codebook_1.unsqueeze(1), myo_embd_norm.unsqueeze(0), dim=-1)
        max_0, idx_0 = torch.max(sims_0, dim=0)
        max_1, idx_1 = torch.max(sims_1, dim=0)
        if max_0 > max_1:
            pred['myo'] = 0
        else:
            pred['myo'] = 1

        aorta_tp_embd_norm = F.normalize(aorta_tp_proj, p=2, dim=1) # 1x768
        curr_codebooks = codebooks['aorta_tp']
        codebook_1 = curr_codebooks[1]
        codebook_0 = curr_codebooks[0]
        codebook_1 = F.normalize(codebook_1, p=2, dim=1) 
        codebook_0 = F.normalize(codebook_0, p=2, dim=1) 
        sims_0 = F.cosine_similarity(codebook_0.unsqueeze(1), aorta_tp_embd_norm.unsqueeze(0), dim=-1)
        sims_1 = F.cosine_similarity(codebook_1.unsqueeze(1), aorta_tp_embd_norm.unsqueeze(0), dim=-1)
        max_0, idx_0 = torch.max(sims_0, dim=0)
        max_1, idx_1 = torch.max(sims_1, dim=0)
        if max_0 > max_1:
            pred['aorta_tp'] = 0
        else:
            pred['aorta_tp'] = 1

    return pred