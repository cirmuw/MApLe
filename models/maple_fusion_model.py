import sys
from pathlib import Path

import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F

from models.patch_autoencoder import ImageEncoder
from models.bert_subcluster import ClusterEmbedding


class TransformerWithAttentionPooling(nn.Module):
    """
    A ccustom transformer network with an attention pooling.


    Attributes:
        pos_embd (nn.Parameter): Learnable positional embedding.
        encoder (nn.TransformerEncoder): The transformer encoder.
        query (nn.Parameter): Learnable query for the attention pooling.
        key_proj (nn.Linear): Linear projection of the key embeddings before the pooling.
    """
    def __init__(self, embed_dim, num_heads, num_layers, ff_dim, dropout=0.1):
        """
        Initializes the transformer network.

        """
        super().__init__()

        self.pos_emb = nn.Parameter(torch.randn(1, 512, embed_dim))  

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.query = nn.Parameter(torch.randn(1, embed_dim))

        self.key_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        """
        Computes the attention pooling.

        Args:
            x (torch.tensor): All patch embeddings that should be pooled together
        
        Returns:
            class_embedding (torch.tensor): The pooled embedding from all patches.
        """
        B, T, D = x.size()

        pos = self.pos_emb[:, :T, :]
        x = x + pos

        enc = self.encoder(x)  

        q = self.query.expand(B, -1)       
        q = q.unsqueeze(1)                    

        k = self.key_proj(enc)               

        scores = torch.bmm(q, k.transpose(1, 2)) 
        weights = F.softmax(scores, dim=-1)         

        class_embedding = torch.bmm(weights, enc).squeeze(1) 

        return class_embedding

class FuseImagesReports3D(nn.Module):
    """
    A custom model to align 3D images and reports.


    Attributes:
        image_encoding (ImageEncoder): Encodes patches of the image dependent on anatomical regions.
        reports_encoding (ClusterEmbedding): Embedds sentences of the report.
        calc_projection (TransformerWithAttentionPooling): Pools together all patches from the coronary artery and projects them into the calcification space.
        stenosis_projection (TransformerWithAttentionPooling): Pools together all patches from the coronary artery and projects them into the stenosis space.
        aorta_tp_projection (TransformerWithAttentionPooling): Pools together all patches from the aorta and pulnmonary trunk.
        myo_projection (TransformerWithAttentionPooling): Pools together all patches from the myocardium.
    """
    def __init__(self):
        """
        Initializes the custom fusion model.

        """
        super(FuseImagesReports3D, self).__init__()
        self.image_encoding = ImageEncoder()
        self.reports_encoding = ClusterEmbedding()
        self.calc_projection = TransformerWithAttentionPooling(
                                embed_dim=768,
                                num_heads=12,
                                num_layers=6,
                                ff_dim=3072,
                                dropout=0.1
                            )
        self.stenosis_projection = TransformerWithAttentionPooling(
                                embed_dim=768,
                                num_heads=12,
                                num_layers=6,
                                ff_dim=3072,
                                dropout=0.1
                            )
        self.aorta_tp_projection = TransformerWithAttentionPooling(
                                embed_dim=768,
                                num_heads=12,
                                num_layers=6,
                                ff_dim=3072,
                                dropout=0.1
                            )
        self.myo_projection = TransformerWithAttentionPooling(
                                embed_dim=768,
                                num_heads=12,
                                num_layers=6,
                                ff_dim=3072,
                                dropout=0.1
                            )
    
    def forward(self, sub_labels_gt:torch.tensor, higher_labels_gt:torch.tensor, image:torch.tensor, seg_ca:torch.tensor, seg_hc:torch.tensor, all_tokens_real_report:torch.tensor, all_attn_mask_real_report:torch.tensor, codebooks:list, augment:bool) -> torch.tensor: 
        """
        Computes the finding dependent embeddings of the image patches as well as the sentence embeddings for the report.

        Args:
            sub_labels_gt (torch.tensor): The real sub labels (state) of each sentence in the report.
            higher_labels_gt (torch.tensor): The real higher labels (finding) of each sentence in the report.
            image (torch.tensor): The image from which embeddings should be generated.
            seg_ca (torch.tensor): The segmentation of the coronary arteries.
            seg_hc (torch.tensor): The segmentation of the heartchambers, aorta, pulmonary trunk and myocardium.
            all_tokens_real_report (torch.tensor): The tokens of the corresponding report split into sentences.
            all_attn_mask_real_report (torch.tensor): The attention mask of the corresponding report split into sentences.
            augment (bool): Indicates if the patches of the image should be augmented when encoded.

        Returns: 
            embeddings_patches (dict): The embeddings of each of patches split into findings.
            cls_embeddings_report_lower (torch.tensor): The embeddings of each sentence in the report.
            higher_labels (list): The new higher labels of the sentences after filtering.
            sub_labels (list): The predicted sub labels for each sentence.
            new_sub_labels_gt (list): The new true sub labels of the sentences after filtering.
        """
        j = 0
        single_img = image[j,::,::,::,::].unsqueeze(0)
        single_seg_ca = seg_ca[j,::,::,::].unsqueeze(0)
        single_seg_hc = seg_hc[j,::,::,::].unsqueeze(0)
        current_org_image = single_img
        tokens_real_report = all_tokens_real_report[j,::,::]
        attn_mask_real_report = all_attn_mask_real_report[j,::,::]
        embeddings_patches = {'calc':[],
                                'stenosis':[],
                                'myo':[],
                                'aorta_tp':[]}                  
        with torch.no_grad():
            z_ca, z_aorta_tp, z_myo = self.image_encoding(single_img, single_seg_ca, single_seg_hc, augment)
        calc_proj = self.calc_projection(z_ca.unsqueeze(0).to('cuda'))  # 1 x num_patches x 768 -> 1x768
        embeddings_patches['calc'] = calc_proj
        sten_proj = self.stenosis_projection(z_ca.unsqueeze(0).to('cuda'))
        embeddings_patches['stenosis'] = sten_proj
        myo_proj = self.myo_projection(z_myo.unsqueeze(0).to('cuda'))
        embeddings_patches['myo'] = myo_proj
        aorta_tp_proj = self.aorta_tp_projection(z_aorta_tp.unsqueeze(0).to('cuda'))
        embeddings_patches['aorta_tp'] = aorta_tp_proj


        cls_embeddings_report_lower_projected = []
        cls_embeddings_report_lower = []
        higher_labels = []
        sub_labels = []
        new_sub_labels_gt = []
        for k in range(tokens_real_report.size(0)):
            tokens_sentence = tokens_real_report[k,::].unsqueeze(0)
            attn_mask_sentence = attn_mask_real_report[k,::].unsqueeze(0)
            higher_label_gt = higher_labels_gt[k]
            if (attn_mask_sentence != 0.0).any():
                with torch.no_grad():
                    sub_cluster, cls_embedding_lower = self.reports_encoding(tokens_sentence.to('cuda'), attn_mask_sentence.to('cuda'), higher_label_gt)
                if higher_label_gt != 0 and higher_label_gt != 6 and higher_label_gt != 4 and higher_label_gt != 5 and higher_label_gt != 7:
                    sub_labels.append(sub_cluster)
                    higher_labels.append(higher_label_gt)
                    cls_embeddings_report_lower.append(cls_embedding_lower)
                    new_sub_labels_gt.append(sub_labels_gt[k])
        if len(cls_embeddings_report_higher) > 0:
            cls_embeddings_report_lower = torch.cat(cls_embeddings_report_lower, dim=0)

            return embeddings_patches, cls_embeddings_report_lower, higher_labels, sub_labels, new_sub_labels_gt
        else:
            return None, None, None, None, None