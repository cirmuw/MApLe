import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

class ClusterEmbedding(nn.Module):
    """
    The custom model for embedding sentences from the reports.

    Attributes:
        bert_encoder_calc (AutoModel): Encoder for the calcification finding.
        bert_encoder_stenosis (AutoModel): Encoder for the stenosis finding.
        bert_encoder_myo (AutoModel): Encoder for the myocardium finding.
        bert_encoder_aorta_tp (AutoModel): Encoder for the aorta/tp finding.

        classifier_calc (nn.Linear): Classifier for the calcification finding..
        classifier_stenosis (nn.Linear): Classifier for the stenosis finding.
        classifier_myo (nn.Linear): Classifier for the myocardium finding.
        classifier_aorta_tp (nn.Linear): Classifier for the aorta/tp finding.

    """
    def __init__(self):
        """
        Initializes the EmbeddingReports custom model.
        
        """
        super(ClusterEmbedding, self).__init__()
        model_name = "deepset/gbert-base"
        self.bert_encoder_calc = AutoModel.from_pretrained(model_name)
        self.bert_encoder_stenosis = AutoModel.from_pretrained(model_name)
        self.bert_encoder_myo = AutoModel.from_pretrained(model_name)
        self.bert_encoder_aorta_tp = AutoModel.from_pretrained(model_name)


        self.classifier_calc = nn.Linear(768, 2)
        self.classifier_stenosis = nn.Linear(768, 2)
        self.classifier_myo = nn.Linear(768, 2)
        self.classifier_aorta_tp = nn.Linear(768, 2)


        
        
    def forward(self, token_ids, atten_mask, higher_label_gt) -> torch.tensor:
        """
        Computes the embeddings per sentence of the report.

        Args:
            token_ids (torch.tensor): The token ids for a single sentence.
            atten_mask (torch.tensor): The attention mask for a single sentence.
            higher_label_gt (list): The higher label (finding) for the sentence.
        
        Returns:
            sub_cluster (torch.tensor): The predicted sub cluster (state) of the sentence.
            projected_cls (torch.tensor): The embedding of the sentence.
        """

        cluster = higher_label_gt
        if cluster == 0:
            new_embedding = self.bert_encoder_calc(input_ids=token_ids, attention_mask=atten_mask)
            projected_cls = new_embedding.last_hidden_state[:, 0, :]
            sub_cluster = self.classifier_calc(projected_cls)
        elif cluster == 1:
            new_embedding = self.bert_encoder_stenosis(input_ids=token_ids, attention_mask=atten_mask)
            projected_cls = new_embedding.last_hidden_state[:, 0, :]
            sub_cluster = self.classifier_stenosis(projected_cls)
        elif cluster == 2:
            new_embedding = self.bert_encoder_myo(input_ids=token_ids, attention_mask=atten_mask)
            projected_cls = new_embedding.last_hidden_state[:, 0, :]
            sub_cluster = self.classifier_myo(projected_cls)
        elif cluster == 3:
            new_embedding = self.bert_encoder_aorta_tp(input_ids=token_ids, attention_mask=atten_mask)
            projected_cls = new_embedding.last_hidden_state[:, 0, :]
            sub_cluster = self.classifier_aorta_tp(projected_cls)

        probs = torch.softmax(sub_cluster, dim=1)
        sub_cluster = torch.argmax(probs, dim=1)
        return sub_cluster, projected_cls
