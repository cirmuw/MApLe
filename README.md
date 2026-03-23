Code repository for the 2026 MIDL paper
# MApLe: Multi-instance Alignment of Diagnostic Reports and Large Medical Images

MApLe (Multi-instance Alignment of Diagnostic Reports and Large Medical Images) is a multi-task, multi-instance vision language alignment approach. It disentangles the concepts of anatomical region and diagnostic finding, and links local image information to sentences in a patch-wise approach. The method consists of a text embedding trained to capture anatomy and diagnostic concepts in sentences, a patch-wise image encoder conditioned on anatomical structures, and a multi-instance alignment of these representations. 

---

## Method
MApLe uses three networks:
1. **Patch Encoder:** Splits image regions into patches based on a segmentation mask. The image regions are: coronary arteries, myocardium and the aorta and pulmonary trunk. 
2. **Report Encoding:** Encodes single sentences from a report dependend on the finding it describes. The findings are: calcification, stenosis, anomalies in the myocardium and a dilated aorta or pulmonary trunk.
3. **Projection Layers:** The patch embeddings from anatomical regions are pooled together and projected. The coronary arteries patches have two layers, one for the calcification finding and one for the stenosis findign.

During inference, the patch encoder and projection layers are utilized. We get four embeddings, one for each diagnostic finding. The embeddings are compared with their corresponding codebook vectors. The classification label for each finding can be computed based on the cluster the embedding falls in. 

---

## Usage
1. Load the pre-trained model weights and pre-saved codebook vectors with the respective functions in maple_utils.py.
2. A dictionary with predictions for every diagnostic finding can be generated with the function predict in zero_shot_pred.py.

 

