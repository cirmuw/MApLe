import torch.nn as nn
import torch
from torch.utils.checkpoint import checkpoint
from skimage.morphology import skeletonize_3d
import torch.nn.functional as F
from scipy.ndimage import label
import numpy as np
from monai.transforms import (
    Compose,
    RandFlipd,
    RandRotate90d,
    RandGaussianNoised,
    RandAdjustContrastd,
    RandFlip,
    RandRotate90
)
import matplotlib.patches as patches
import numpy as np



def extract_patches(img, seg, patch_size=32, mode='grid', stride=32, patch_stride=10, max_patches=None, augment=False):
    """
    Extracts patches from an image based on the segementation.
    Two modes of extraction are used 'grid' or 'skeleton'. 
    For 'skeleton', the patches are extracted with the middle line of the segmentation in the middle of the patch.

    Args:
        img (torch.tensor): The image from which patches are extracted.
        seg (torch.tensor): The segmentation for the extraction.
        mode (str): 'grid' or 'skeleton'.
        stride (int): For the 'grid' mode: the stride of the patch extraction.
        patch_stride (int): For the 'skeleton' mode: the stride of the patch extraction.
        max_patches (int): The maximum number of patches that should be extracted.
        augment (boolean): Indicates if the patches should be augmented or not.
    
    Returns:
        patches_vol (list): A list with all extracted patches as tensors.
        bboxes (list): A list with the bounding boxes of the patches.
    """
    assert img.shape == seg.shape

    if isinstance(patch_size, int):
        ps_z = ps_y = ps_x = patch_size
    else:
        ps_z, ps_y, ps_x = patch_size

    D, H, W = img.shape

    patches_vol = []
    patches_mask = []
    bboxes = []
    centers = []
    if augment:
        aug = Compose([
            RandRotate90d(keys=["img", "seg"], prob=0.5, spatial_axes=(0,1)),
            RandRotate90d(keys=["img", "seg"], prob=0.5, spatial_axes=(0,2)),
            RandRotate90d(keys=["img", "seg"], prob=0.5, spatial_axes=(1,2)),
            RandFlipd(keys=["img", "seg"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["img", "seg"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["img", "seg"], prob=0.5, spatial_axis=2),
        ])
    if mode == "grid":
        for z in range(0, D - ps_z + 1, stride):
            for y in range(0, H - ps_y + 1, stride):
                for x in range(0, W - ps_x + 1, stride):
                    seg_patch = seg[z:z+ps_z, y:y+ps_y, x:x+ps_x]
                    if np.sum(seg_patch) == 0:
                        continue
                    img_patch = torch.from_numpy(img[z:z+ps_z, y:y+ps_y, x:x+ps_x].astype(np.float32))
                    seg_patch = torch.from_numpy(seg[z:z+ps_z, y:y+ps_y, x:x+ps_x].astype(np.uint8))
                    if augment:
                        sample = aug({"img": img_patch[None, ...], "seg": seg_patch[None, ...]})
                        img_patch = sample["img"][0]  
                        seg_patch = sample["seg"][0]

                    patches_vol.append(img_patch)
                    patches_mask.append(seg_patch)
                    centers.append((z + ps_z//2, y + ps_y//2, x + ps_x//2))
                    bboxes.append(((z, z+ps_z), (y, y+ps_y), (x, x+ps_x)))

    elif mode == "skeleton":
        labeled, num_features = label(seg)
        skel_coords = []

        for cid in range(1, num_features + 1):
            component = (labeled == cid)
            sk = skeletonize_3d(component.astype(np.uint8))
            coords = np.argwhere(sk)
            skel_coords.extend(coords)

        skel_coords = sorted(skel_coords, key=lambda c: (c[0], c[1], c[2]))
        skel_coords = skel_coords[::patch_stride]
        occupied = np.zeros_like(seg, dtype=np.uint8)
        covered_points = np.zeros(len(skel_coords), dtype=bool)

        for i, (zc, yc, xc) in enumerate(skel_coords):
            if covered_points[i]:
                continue

            z = int(zc - ps_z // 2)
            y = int(yc - ps_y // 2)
            x = int(xc - ps_x // 2)

            z = np.clip(z, 0, D - ps_z)
            y = np.clip(y, 0, H - ps_y)
            x = np.clip(x, 0, W - ps_x)

            patch_area = occupied[z:z+ps_z, y:y+ps_y, x:x+ps_x]

            img_patch = torch.from_numpy(img[z:z+ps_z, y:y+ps_y, x:x+ps_x].astype(np.float32))
            seg_patch = torch.from_numpy(seg[z:z+ps_z, y:y+ps_y, x:x+ps_x].astype(np.uint8))
            if augment:
                sample = aug({"img": img_patch[None, ...], "seg": seg_patch[None, ...]})
                img_patch = sample["img"][0]  
                seg_patch = sample["seg"][0]

            patches_vol.append(img_patch)
            patches_mask.append(seg_patch)
            centers.append((z + ps_z//2, y + ps_y//2, x + ps_x//2))
            bboxes.append(((z, z+ps_z), (y, y+ps_y), (x, x+ps_x)))

            occupied[z:z+ps_z, y:y+ps_y, x:x+ps_x] = 1
            covered_points[i] = True

    else:
        raise ValueError("mode must be 'grid' or 'skeleton'")

    if max_patches is not None and len(patches_vol) > max_patches:
        idx = np.random.choice(len(patches_vol), size=max_patches, replace=False)
        patches_vol = [patches_vol[i] for i in idx]
        patches_mask = [patches_mask[i] for i in idx]
        centers = [centers[i] for i in idx]
        bboxes = [bboxes[i] for i in idx]

    return patches_vol, bboxes

class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
        )
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.activation(x + self.block(x))

def encode_in_batches(encoder, patches, batch_size=32, device='cuda', max_recons=100,decode=False):
    """
    Encodes patches in batches.

    Args:
        encoder (SmallPatchEncoder): The encoder that should be used.
        patches (torch.tensor): The patches that should be embedded.
        batch_size (int): The batch size that is utilized.
        device (str): 'cuda' or 'cpu'.
        max_recons (int): The maximum number of reconstructions that is generated.
    
    Returns:
        zs (torch.tensor): The embeddings.
        recons (torch.tensor): The reconstructed patches.
        selected_patches (torch.tensor): The selected patches.
    """
    n_patches = patches.shape[0]
    recon_indices = torch.arange(n_patches)
    if decode and n_patches > max_recons:
        recon_indices = torch.randperm(n_patches)[:max_recons]
    recons = []
    zs = []
    selected_patches = patches[recon_indices]
    for start in range(0, selected_patches.shape[0], batch_size):
        end = min(start + batch_size, selected_patches.shape[0])
        batch = selected_patches[start:end]
        recon, z = encoder(batch.to(device),decode)
        recons.append(recon)
        zs.append(z.cpu())
        torch.cuda.empty_cache()
    zs = torch.cat(zs, dim=0)
    if decode:
        recons = torch.cat(recons, dim=0)
    else:
        recons = selected_patches
    return zs, recons, selected_patches


class SmallPatchEncoder(nn.Module):
    """
    The encoder for small patches. Generates embeddings and reconstructions for given patches.

    Attributes:
        ps (int): The patch size.
        z_dim (int): The embedding dimension.
        n_layers (int): The number of layers.
        base_channels (int): The number of base channels.
    """
    def __init__(self, patch_size=64, num_layers=5, z_dim=128, base_channels=32):
        """
        Initializes the image encoder.

        Args:
            patch_size: The patch size.
            z_dim: The embedding dimension.
            num_layers: The number of layers.
            base_channels: The number of base channels.
        """
        super().__init__()
        self.ps = patch_size
        self.z_dim = z_dim
        self.n_layers = num_layers
        self.base_channels = base_channels

        enc_convs = nn.ModuleList()
        in_channels = 1
        channels = base_channels

        if patch_size == 32:
            strides = [2, 2, 1, 1, 1]  
        else:
            strides = [2, 2, 2, 1, 1]  

        assert len(strides) == num_layers

        for s in strides:
            block = nn.Sequential(
                nn.Conv3d(in_channels, channels, kernel_size=3, stride=s, padding=1),
                nn.BatchNorm3d(channels),
                nn.LeakyReLU(0.2, inplace=True),
                ResBlock3D(channels)
            )
            enc_convs.append(block)
            in_channels = channels
            channels *= 2

        self.encoder = nn.Sequential(*enc_convs)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.ps, self.ps, self.ps)
            x = dummy
            for layer in enc_convs:
                x = layer(x)
            self.bottleneck_shape = x.shape[1:]  # (C, D, H, W)
            bottleneck_size = x.numel()

        self.fc_mu = nn.Linear(bottleneck_size, z_dim)
        self.fc_dec = nn.Linear(z_dim, bottleneck_size)

        dec_layers = []
        in_channels = self.bottleneck_shape[0]
        out_channels = in_channels // 2

        for s in reversed(strides):
            dec_layers.append(
                nn.ConvTranspose3d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=s,
                    padding=1,
                    output_padding=1 if s == 2 else 0
                )
            )
            dec_layers.append(nn.BatchNorm3d(out_channels))
            dec_layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_channels = out_channels
            out_channels = max(out_channels // 2, base_channels)

        self.decoder = nn.Sequential(*dec_layers)
        self.dec_final = nn.Conv3d(base_channels, 1, kernel_size=3, padding=1)


    def encode(self, x):
        x = self.encoder(x)
        return self.fc_mu(x.view(x.size(0), -1))

    def decode(self, z):
        B = z.size(0)
        x = self.fc_dec(z)
        x = x.view(B, *self.bottleneck_shape)
        x = self.decoder(x)
        x = torch.sigmoid(self.dec_final(x))
        if x.shape[-1] != self.ps:
            x = F.interpolate(x, size=(self.ps,) * 3, mode="trilinear")
        return x

    def forward(self, x,decode):
        """
        Generates the embedding and reconstruction of patches.

        Args:
            x (torch.tensor): The patches that should be encoded/decoded.
        
        Returns:
            x_rec (torch.tensor): The reconstructed patches.
            z (torch.tensor): The embedded patches.
        """
        z = self.encode(x)
        if decode:
            x_rec = self.decode(z)
        else:
            x_rec = 0
        return x_rec, z

class ImageEncoder(nn.Module):
    """
    The custom image encoder.

    Attributes:
        ca_encoder(SmallPatchEncoder): The encoder from patches from the coronary arteries.
        aorta_tp_encoder(SmallPatchEncoder): The encoder from patches from the aorta and pulmonary trunk.
        myo_encoder(SmallPatchEncoder): The encoder from patches from the myocardium.
    """
    def __init__(self):
        """
        Initializes the image encoder.

        """
        super(ImageEncoder, self).__init__()
        self.ca_encoder  = SmallPatchEncoder(
            patch_size=32,     
            num_layers=5,    
            z_dim=768,
            base_channels=32
        )
        self.aorta_tp_encoder = SmallPatchEncoder(patch_size=64, num_layers=5, z_dim=768)
        self.myo_encoder = SmallPatchEncoder(patch_size=64, num_layers=5, z_dim=768)


    def forward(self, img, seg_ca, seg_hc, augment,decode):
        """
        Computes the embeddings embeddings and reconstructions for each class of patches.

        Args:
            img (torch.tensor): The 3D image that should be encoded.
            seg_ca (torch.tensor): The segmentation of the coronary arteries.
            seg_hc (torch.tensor): The segmentation of the heartchambers, aorta, pulmonary trunk and myocardium.
            augment (bool): Indicates if the patches of the image should be augmented when encoded.
        
        Returns:
            z_ca (torch.tensor): The embeddings for every coronary artery patch.
            recon_ca (torch.tensor): The reconstructed coronary artery patches.
            patches_ca (torch.tensor): The real coronary artery patches.
            z_aorta_tp (torch.tensor): The embeddings for every aorta/pulmonary trunk patch.
            recon_aorta_tp (torch.tensor): The reconstructed aorta/pulmonary trunk patches.
            patches_aorta_tp (torch.tensor): The real aorta/pulmonary trunk patches.
            z_myo (torch.tensor): The embeddings for every myocardium patch.
            recon_myo (torch.tensor): The reconstructed coronary artery patches.
            patches_myo (torch.tensor): The real myocardium patches.
        """
        seg_ca = seg_ca.squeeze()  
        image = img.squeeze()   
        img_np  = image.cpu().numpy() if torch.is_tensor(image) else image
        mask_np = seg_ca.cpu().numpy() if torch.is_tensor(seg_ca) else seg_ca
        mask_bin = mask_np.astype(bool)
        patches_ca, bb_boxes_ca = extract_patches(img_np, mask_bin, patch_size=32, mode='skeleton', stride=32, max_patches=None, augment=augment)
        patches_ca = torch.stack(patches_ca, dim=0) # n_patches x 32 x 32 x32
        patches_ca = patches_ca.float()
        patches_ca = patches_ca.unsqueeze(1)   # n_patches x 1 x 32 x 32 x32
        seg_aorta_tp = torch.isin(seg_hc, torch.tensor([1,7], device=seg_hc.device)).to(torch.uint8)
        seg_aorta_tp = seg_aorta_tp.squeeze()
        mask_np = seg_aorta_tp.cpu().numpy() if torch.is_tensor(seg_aorta_tp) else seg_aorta_tp
        mask_bin = mask_np.astype(bool)
        patches_aorta_tp, bb_boxes_aorta_tp = extract_patches(img_np, mask_bin, patch_size=64, mode='skeleton', stride=64, max_patches=None, augment=augment)
        patches_aorta_tp = torch.stack(patches_aorta_tp,dim=0)
        patches_aorta_tp = patches_aorta_tp.unsqueeze(1) 
        patches_aorta_tp = patches_aorta_tp.float()
        seg_myo = torch.isin(seg_hc, torch.tensor([4], device=seg_hc.device)).to(torch.uint8)
        seg_myo = seg_myo.squeeze()
        mask_np = seg_myo.cpu().numpy() if torch.is_tensor(seg_myo) else seg_myo
        mask_bin = mask_np.astype(bool)
        patches_myo, bb_myo = extract_patches(img_np, mask_bin, patch_size=64, mode='skeleton', stride=64, patch_stride=40, max_patches=None, augment=augment)
        patches_myo = torch.from_numpy(np.stack(patches_myo, axis=0))
        patches_myo = patches_myo.unsqueeze(1)
        patches_myo = patches_myo.float()

        z_ca, recons_ca, patches_ca = encode_in_batches(self.ca_encoder, patches_ca, batch_size=16,decode=decode) 
        z_aorta_tp, recon_aorta_tp, patches_aorta_tp = encode_in_batches(self.aorta_tp_encoder, patches_aorta_tp, batch_size=16,decode=decode)
        z_myo, recons_myo, patches_myo = encode_in_batches(self.myo_encoder, patches_myo, batch_size=16)

        if decode:
            return z_ca, z_aorta_tp, z_myo, recons_ca, recon_aorta_tp, recons_myo, patches_ca, patches_aorta_tp, patches_myo
        else: 
            return z_ca, z_aorta_tp, z_myo
