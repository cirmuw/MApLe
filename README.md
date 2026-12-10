Code repository for the 2026 MIDL paper
# MApLe: Multi-instance Alignment of Diagnostic Reports and Large Medical Images (https://arxiv.org/abs/2604.13970)

MApLe (Multi-instance Alignment of Diagnostic Reports and Large Medical Images) is a multi-task, multi-instance vision language alignment approach. It disentangles the concepts of anatomical region and diagnostic finding, and links local image information to sentences in a patch-wise approach. The method consists of a text embedding trained to capture anatomy and diagnostic concepts in sentences, a patch-wise image encoder conditioned on anatomical structures, and a multi-instance alignment of these representations. 

---

## Method
The code can train three networks:
1. **Patch Encoder:** Splits image regions into patches based on a segmentation mask. The image regions are: coronary arteries, myocardium and the aorta and pulmonary trunk. 
2. **Report Encoder:** Encodes single sentences from a report dependend on the finding it describes. The findings are: calcification, stenosis, anomalies in the myocardium and a dilated aorta or pulmonary trunk.
3. **MApLe model:** Integrates the patch and report encoder. This is the alignment model that aligns the patch feature space and sentence feature space dependend on the anatomical region of the patches and finding of the sentences.

Before the MApLe model can be trained, the patch and report encoder have to be pre-trained. The report encoder is frozen during the MApLe training while the patch encoder is fine-tuned

During inference, we get four embeddings, one for each diagnostic finding. The embeddings are compared with their corresponding codebook vectors. The classification label for each finding can be computed based on the cluster the embedding falls in. 

---

## Usage
### Sentences higher_label
Each sentence has to have one assigned diagnostic finding (calcification, stenosis, abnormal myocardium or dilated aorta/pulmonary trunk). This can be done by using keyword search based on the reports tha are used. Note that for this code the findings need to correspond to the following integer values:
calcification -  0
stenosis      -  1
myocardium    -  2
aorta/TP      -  3
Keep that in mind when assigning the higher_label to a sentence

### Codebook vectors
The codebook vectors have to be pre-saved before the training of the alignment model. They can be generated with the function get_codebook_vectors in maple_utils.py and loaded with the function load_codebook_vectors in maple_utils.py. The codebook vectors are saved as a dictionary with the keys 'calc', 'stenosis', 'myo' and 'aorta_tp'. 


---

## Training
### Patch Encoder
Trains the model ImageEncoder in patch_autoencoder.py. The function in train_patch_autoencoder.py to train this model expects the train and val dataloader. The dataloader must include the elements image, seg_ca (segmentation of the coronary arteries) and seg_hc (segmentation of the heartchambers, myocardium, aorta and pulmonary trunk), all with the shape BxCxHxWxD, where C must be 1. Additionally, a dictionary parameters must be given which includes the hyperparameters num_epochs, wd (weight decay), lr (learning rate) and batch_size. The hyperparameters used in the paper are given in the config file patch_encoder_parameters.yaml.

### Report Encoder
Trains the model ClusterEmbedding in bert_subcluster.py. The function in train_report_encoding.py to train this model agains expects the train and val dataloader. Here, the dataloader must include the elements tokens and attention_mask (the tokenization must happen with the 'deepset/gbert-base' Autotokenizer from the transformers package), sub_label (indicates the ground truth sub_label, i.e. state of the sentence) and higher_label (indicates the finding of the sentence). Again, a dictionary parameters must be given which includes the hyperparameters num_epochs, wd (weight decay), lr (learning rate) and batch_size. The hyperparameters used in the paper are given in the config file report_encoding_parameters.yaml.

### MApLe
Trains the model FuseImagesReports3D in maple_fusion_model.py. The function in train_maple.py to train this model expects the train and val dataloader. The dataloader must include the elements image, seg_ca and seg_hc (shapes BxCxHxWxD), tokens_report and attention_mask_report (tokens and attention masks from the corresponding reports) and higher_labels (label of the findings described in the report). Additionally a path to the saved codebook vectors has to be given as well as a path to the pre-trained patch encoder and report encoder. A dictionary parameters indicates the hyperparameters num_epochs, wd (weight decay), lr (learning rate), batch_size, alpha and beta (loss weighting). The hyperparameters used in the paper are given in the config file maple_parameters.yaml.
 

