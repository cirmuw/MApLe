import sys
from pathlib import Path
import os
import time
import torch
import torch.nn as nn
import numpy as np
from models.maple_fusion_model import FuseImagesReports3D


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