import os
import gc
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
import torchvision
from torchvision.io import decode_image
from torchvision.utils import make_grid
from torchvision import transforms
import torchvision.transforms.v2 as T
from tqdm import tqdm
from tqdm.auto import tqdm
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn import metrics as mt
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import glob
import wandb
from pytorch_metric_learning import samplers
import csv
import pprint

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device: ", DEVICE)
os.chdir("/jet/home/penuelap")  # python equivalent of %cd /jet/home/penuelap
os.environ['KAGGLE_USERNAME'] = "joaquinpenuelaparra" # TODO: Verify in Settings
os.environ['KAGGLE_API_TOKEN'] = "KGAT_84bebbb8b8d75069e0f81e79ac508981" # TODO: Add Access Token (must be the new token starting with "KGAT_")
import kaggle

api = kaggle.api  # Already authenticated on import
api.competitions_list_cli()

# ============================================================
# Data download (PSC / $LOCAL) 
# ============================================================
 
os.environ['KAGGLE_USERNAME'] = "joaquinpenuelaparra"
os.environ['KAGGLE_API_TOKEN'] = "KGAT_84bebbb8b8d75069e0f81e79ac508981"
 
LOCAL = os.environ.get("LOCAL", os.getcwd()) 
if not os.path.isdir(os.path.join(LOCAL, "hw2p2_data")):
    import kaggle
    import zipfile
    kaggle.api.competition_download_files(
        'hw-2-p-2-fall-2026-student-competition', path=LOCAL
    )
    zip_path = os.path.join(LOCAL, "hw-2-p-2-fall-2026-student-competition.zip")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(LOCAL)
    os.remove(zip_path)

# ============================================================
# Config
# ============================================================

checkpoint_path = "/ocean/projects/cis250019p/penuelap/HW2P2"
data_path = os.path.join(LOCAL, 'hw2p2_data')

config = {
    'data_root': data_path,
    'batch_size': 64,  # Increase this if your GPU can handle it
    'lr': 0.01,
    'epochs': 20,  # 20 epochs is recommended ONLY for the early submission - you will have to train for much longer typically.
    'num_classes': 8631,  # Dataset contains 8631 classes for classification
    'checkpoint_dir': checkpoint_path,
    'augment': True,
    'weight_decay': 5e-4,
    'momentum': 0.9,
    'optimizer': 'SGD',
    'scheduler': 'CosineAnnealingLR',
    'Experiment_name': 'ResNet',
}

# ============================================================
# Data augmentations
# ============================================================
def create_transforms(image_size: int = 112, augment: bool = True) -> T.Compose:
    """Create transform pipeline for face recognition."""

    # Step 1: Basic transformations
    transform_list = [
        
        T.Resize((image_size, image_size)), # Resize the image to the desired size (image_size x image_size)
        T.ToTensor(), # Convert PIL Image to tensor
        T.ToDtype(torch.float32, scale=True), # Convert image to float32 and scale the pixel values to [0, 1]
    ]

    # Step 2: Data augmentation (optional, based on `augment` argument)
    if augment:  # This block will be executed if `augment=True`
        # TODO: Add transformations for data augmentation (e.g., random horizontal flip, rotation, etc.)
        # HINT: What transforms help faces look more varied?
        # Think: Does a horizontally flipped face still look like the same person?
        # What about small rotations or color changes?
        transform_list.extend([
            # Add your augmentations here
            T.RandomHorizontalFlip(0.1), #Takes a single parameter, p (probability of flipping each image).
            T.RandomRotation(degrees=15), # Mild tilt only — mimics natural head pose variation seen in the data without distorting tight/edge-case crops.
            T.ColorJitter(
                brightness=0.2,  # ±25% exposure swing — mimics real lighting variation (e.g. sample #7250) without washing out features.
                contrast=0.2,    # ±25% contrast swing — same realistic-variation logic as brightness.
                saturation=0.2,  # ±25% color intensity swing — plausible camera/compression variation; optional for checkpoint.
                hue=0.05,         # Tiny hue shift only — large values distort skin tone into unrealistic colors, so kept near-imperceptible.
            )
        ])

    # Step 3: Standard normalization for image recognition tasks
    # The Normalize transformation requires mean and std values for each channel (R, G, B).
    # Here, we are normalizing the pixel values to have a mean of 0.5 and std of 0.5 for each channel.
    transform_list.extend([
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # Standard mean and std for face recognition tasks
    ])

    # Return the composed transformation pipeline
    return T.Compose(transform_list)

train_transforms = create_transforms(augment=config['augment'])
val_transforms = create_transforms(augment=False)

# ============================================================
# Datasets and DataLoaders
# ============================================================
# ---- Classification Datasets and Dataloaders ----
class ImageDataset(Dataset):
    """Custom dataset for loading images with optional labels."""

    def __init__(self, root, transform, num_classes=None, preload=False):
        """
        Args:
            root (str): Dataset root directory.
                Expected structure:
                  - labeled:
                        root/
                          images/
                          labels.txt   (img label)
                  - unlabeled:
                        root/
                          images/
            transform (callable): Transform applied to images.
            num_classes (int, optional): Number of classes to keep (labeled only).
            preload (bool): Preload images into memory.
        """
        self.root = root
        self.transform = transform
        self.preload = preload

        self.image_paths = []
        self.labels = None      # None → unlabeled dataset
        self.classes = None
        self.images = []

        labels_file = os.path.join(self.root, "labels.txt")
        images_dir = os.path.join(self.root, "images")

        # --------------------------------------------------
        # Detect labeled vs unlabeled dataset
        # --------------------------------------------------
        has_labels = os.path.exists(labels_file)

        if has_labels:
            self.labels = []
            self.classes = set()

            with open(labels_file, "r") as f:
                lines = f.readlines()

            # Sort by label (keeps your original behavior)
            lines = sorted(lines, key=lambda x: int(x.strip().split(" ")[-1]))

            all_labels = sorted(set(int(line.strip().split(" ")[1]) for line in lines))

            if num_classes is not None:
                selected_classes = set(all_labels[:num_classes])
            else:
                selected_classes = set(all_labels)

            for line in tqdm(lines, desc="Loading labeled dataset"):
                img_path, label = line.strip().split(" ")
                label = int(label)

                if label in selected_classes:
                    self.image_paths.append(os.path.join(images_dir, img_path))
                    self.labels.append(label)
                    self.classes.add(label)

            self.classes = sorted(self.classes)

            assert len(self.image_paths) == len(self.labels), "Images and labels mismatch!"

        else:
            # --------------------------------------------------
            # Unlabeled dataset: load all images from images/
            # --------------------------------------------------
            image_files = sorted(os.listdir(images_dir))

            for img in tqdm(image_files, desc="Loading unlabeled dataset"):
                self.image_paths.append(os.path.join(images_dir, img))

        # --------------------------------------------------
        # Preload images if requested
        # --------------------------------------------------
        if self.preload:
            self.images = [
                decode_image(p, mode="RGB") / 255.0
                for p in tqdm(self.image_paths, desc="Preloading images")
            ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        if self.preload:
            image = self.images[idx]
        else:
            image = decode_image(self.image_paths[idx], mode="RGB") / 255.0

        image = self.transform(image)

        # Return with or without label
        if self.labels is not None:
            return image, self.labels[idx]
        else:
            return image


gc.collect()
cls_data_dir = os.path.join(config['data_root'], 'cls_data')

# Datasets
cls_train_dataset = ImageDataset(os.path.join(cls_data_dir, 'train'), train_transforms, config['num_classes'])
cls_val_dataset = ImageDataset(os.path.join(cls_data_dir, 'dev'), val_transforms, config['num_classes'])
cls_test_dataset = ImageDataset(os.path.join(cls_data_dir, 'test'), val_transforms, config['num_classes'])

assert cls_train_dataset.classes == cls_val_dataset.classes, "Class mismatch!"

# Dataloaders
# cls_train_loader = torch.utils.data.DataLoader(
#     dataset=cls_train_dataset,
#     num_workers=4,
#     batch_size=config['batch_size'],
#     pin_memory=True,
#     shuffle=True,
# )

# cls_val_loader = torch.utils.data.DataLoader(
#     dataset=cls_val_dataset,
#     num_workers=4,
#     batch_size=config['batch_size'],
#     pin_memory=True,
#     shuffle=True,
# )

# cls_test_loader = torch.utils.data.DataLoader(
#     dataset=cls_test_dataset,
#     num_workers=4,
#     batch_size=config['batch_size'],
#     pin_memory=True,
#     shuffle=True,
# )

# ---- Verification Dataset and Dataloaders ----
class ImagePairDataset(Dataset):
    """Custom dataset for loading and transforming image pairs (labeled or unlabeled)."""

    def __init__(self, root, pairs_file, transform, preload=False):
        """
        Args:
            root (str): Path to the directory containing the images.
            pairs_file (str): File with:
                - img1 img2 label   (labeled)
                - img1 img2         (unlabeled)
            transform (callable): Transform to apply to images.
            preload (bool): Whether to preload images into memory.
        """
        self.root = root
        self.transform = transform
        self.preload = preload

        self.image1_paths = []
        self.image2_paths = []
        self.matches = None  # None → unlabeled dataset

        # Read file
        with open(pairs_file, "r") as f:
            lines = f.readlines()

        # Detect whether labels exist
        first_cols = lines[0].strip().split()
        has_labels = len(first_cols) == 3

        if has_labels:
            self.matches = []

        for line in tqdm(lines, desc="Loading dataset"):
            parts = line.strip().split()

            if has_labels:
                img1, img2, match = parts
                self.matches.append(int(match))
            else:
                img1, img2 = parts

            self.image1_paths.append(os.path.join(self.root, img1))
            self.image2_paths.append(os.path.join(self.root, img2))

        assert len(self.image1_paths) == len(self.image2_paths)
        if has_labels:
            assert len(self.matches) == len(self.image1_paths)

        # Preload images if requested
        if self.preload:
            self.image1_cache = [
                decode_image(p, mode="RGB") / 255.0
                for p in tqdm(self.image1_paths, desc="Preloading image1")
            ]
            self.image2_cache = [
                decode_image(p, mode="RGB") / 255.0
                for p in tqdm(self.image2_paths, desc="Preloading image2")
            ]

    def __len__(self):
        return len(self.image1_paths)

    def __getitem__(self, idx):
        # Load images
        if self.preload:
            img1 = self.image1_cache[idx]
            img2 = self.image2_cache[idx]
        else:
            img1 = decode_image(self.image1_paths[idx], mode="RGB") / 255.0
            img2 = decode_image(self.image2_paths[idx], mode="RGB") / 255.0

        img1 = self.transform(img1)
        img2 = self.transform(img2)

        # Return with or without label
        if self.matches is not None:
            return img1, img2, self.matches[idx]
        else:
            return img1, img2


gc.collect()
ver_data_dir = os.path.join(config['data_root'], 'ver_data')

# Datasets
ver_val_dataset = ImagePairDataset(ver_data_dir, os.path.join(config['data_root'], 'val_pairs.txt'), val_transforms)
ver_test_dataset = ImagePairDataset(ver_data_dir, os.path.join(config['data_root'], 'test_pairs.txt'), val_transforms)

# Dataloader
# ver_val_loader = torch.utils.data.DataLoader(
#     dataset=ver_val_dataset,
#     num_workers=0,
#     batch_size=config['batch_size'],
#     pin_memory=True,
#     shuffle=True,
# )
# ver_test_loader = torch.utils.data.DataLoader(
#     dataset=ver_test_dataset,
#     num_workers=0,
#     batch_size=config['batch_size'],
#     pin_memory=True,
#     shuffle=False,
# )

# ============================================================
# Model Architecture
# ============================================================
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # This conv does double duty: it's where channel count changes (in_channels -> out_channels) AND where spatial downsampling happens (via `stride`), if this is the first block of a stage.
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=3//2, bias=False) # bias=False because BatchNorm right after already learns a shift
        self.bn1 = nn.BatchNorm2d(num_features = out_channels)  
        self.relu1 = nn.ReLU()         

        # Its job is to refine features at the NEW shape, not to resize.
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=3//2, bias=False)
        self.bn2 = nn.BatchNorm2d(num_features = out_channels)  

        # --- Shortcut path ---
        # Under what condition does `x`NOT already match the shape of conv2's output?
        if stride != 1 or in_channels != out_channels:
            # Projection: 1x1 conv just reshapes channels/resolution,
            # no 3x3 "feature learning" needed here — it's a bookkeeping op.
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None  # pure identity, no params needed

        # --- Final activation --- weight -> relu -> weight -> (+) -> relu
        self.relu2 = nn.ReLU()

    def forward(self, x):

        # Main path: conv -> bn -> relu -> conv -> bn (notice: NO relu directly after bn2 — that happens after the add)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # THE residual connection — this line is why nn.Sequential couldn't express this block at all
        identity = x if self.shortcut is None else self.shortcut(x)
        out = out + identity
        out = self.relu2(out) # Activation happens on the SUM, not on either branch alone
        return out


class Network(nn.Module):
    """
    Simple 5-layer CNN backbone for face classification and feature extraction.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        self.stem = nn.Sequential(nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, padding=7//2, stride=4), nn.BatchNorm2d(num_features=64), nn.ReLU())
        self.stage1 = self._make_stage(in_channels=64, out_channels=64, stride = 2, num_blocks = 3)   
        self.stage2 = self._make_stage(in_channels=64, out_channels=128, stride = 2, num_blocks = 4)   
        self.stage3 = self._make_stage(in_channels=128, out_channels=256, stride = 2, num_blocks = 6) 
        self.stage4 = self._make_stage(in_channels=256, out_channels=512, stride = 2, num_blocks = 3)   
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.flatten = nn.Flatten()
        self.cls_layer = nn.Linear(512, num_classes)

    def _make_stage(self, in_channels, out_channels, num_blocks, stride):
            layers = []
            layers.append(ResidualBlock(in_channels, out_channels, stride=stride))  
            for _ in range(num_blocks - 1):
                layers.append(ResidualBlock(out_channels, out_channels, stride=1))
            return nn.Sequential(*layers)

    def forward(self, x, return_feats: bool = False):
        """
        Args:
            x (Tensor): Input image batch of shape (B, 3, H, W)
            return_feats (bool): If True, return only feature embeddings

        Returns:
            dict with keys:
                - 'feats': feature embeddings
                - 'out': classification logits
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        feats = self.flatten(self.pool(x))

        if return_feats:
            return feats

        out = self.cls_layer(feats)
        return {"feats": feats, "out": out}


# Initialize model
model = Network(num_classes=config["num_classes"]).to(DEVICE)
summary(model, (3, 112, 112))
total_params = sum(p.numel() for p in model.parameters())
print(total_params)
assert total_params < 30000000


# ============================================================
# Loss | Optimizer | Scheduler
# ============================================================
# Cross-entropy loss is standard for multi-class classification.
# Label smoothing can help regularization when the number of classes is large.
criterion = nn.CrossEntropyLoss()

# SGD with momentum is a strong baseline for CNN training.
# Weight decay provides L2 regularization and helps prevent overfitting.
optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'], momentum=config['momentum'], weight_decay=config['weight_decay'])

# Cosine annealing smoothly decays the learning rate to zero over training.
# It decays the LR on a predetermined curve purely as a function of epoch number, regardless of how training is actually going. It doesn't look at your validation metrics at all.
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

# GradScaler enables stable mixed-precision training on supported GPUs (e.g., T4, V100).
# This reduces memory usage and can significantly speed up training.
scaler = torch.amp.GradScaler(device='cuda')

# ============================================================
# Metrics
# ============================================================
class AverageMeter:
    """
    Tracks and computes the running average of a scalar metric.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n: int = 1):
        self.val = float(val)
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, topk=(1,)):
    """
    Computes top-k accuracy for the given logits and targets.

    Args:
        logits (Tensor): Model outputs of shape (B, C)
        targets (Tensor): Ground-truth labels of shape (B,)
        topk (tuple): Values of k for top-k accuracy

    Returns:
        List[Tensor]: Accuracy values in percentage for each k
    """
    maxk = min(max(topk), logits.size(1))
    batch_size = targets.size(0)

    _, preds = logits.topk(maxk, dim=1, largest=True, sorted=True)
    preds = preds.t()
    correct = preds.eq(targets.view(1, -1))

    accuracies = []
    for k in topk:
        k = min(k, maxk)
        correct_k = correct[:k].reshape(-1).float().sum(0)
        accuracies.append(correct_k * 100.0 / batch_size)

    return accuracies


def verification_metrics(labels, scores, fpr_targets=None):
    """
    Computes standard verification metrics: ACC, EER, AUC, and TPR@FPR.

    Args:
        labels (list or array): Binary labels (0 or 1)
        scores (list or array): Similarity scores
        fpr_targets (list, optional): Target FPR values for reporting TPR

    Returns:
        dict: Verification metrics
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores)

    # TODO (SOLVED): Compute verification metrics. Hint: Read the documentation for sklearn.metrics.roc_curve
    # ROC curve: sweeps every possible decision threshold and computes, at each one,
    #   FPR(t) = FP(t) / neg_count   (fraction of negative pairs wrongly called a match)
    #   TPR(t) = TP(t) / pos_count   (fraction of positive pairs correctly called a match)
    fpr, tpr, _ = mt.roc_curve(labels, scores)

    # Continuous interpolation of the discrete (fpr, tpr) points from roc_curve,
    # so we can evaluate TPR at any arbitrary FPR value (needed for EER and TPR@FPR).   
    roc_interp = interp1d(fpr, tpr, bounds_error=False, fill_value=(0.0, 1.0)) #This gives you a continuous function mapping FPR → TPR

    # Equal Error Rate (EER): the FPR value x where FAR = FRR, i.e. FAR(x) = x, FRR(x) = 1 - TPR(x) 
    # so we solve for the root of: f(x) = FRR(x) - FAR(x) = (1 - x) - roc_interp(x) = 0
    # Hint: You might find brentq from scipy.optimize helpful to compute EER
    f = lambda x: (1.0 - x) - roc_interp(x)
    eer = brentq(f, 0., 1.)*100

    # Area Under Curve (AUC): integral of TPR over FPR across the whole ROC curve. AUC = ∫ TPR(fpr) d(fpr) over fpr in [0, 1]. 1.0 = perfect ranking, 0.5 = random guessing. Expressed as a percentage.
    # Hint: Use mt.auc to compute AUC
    # Be careful to multiply by 100.0 to express as percentage
    auc = mt.auc(fpr, tpr)*100 #computes the area under the ROC curve you already have from roc_curve.

    # TODO (SOLVED): Compute TNR, pos_count, neg_count, and accuracy
    # Hint: Use fpr and tpr to compute TNR
    # Hint: pos_count is the number of positive labels (1s)
    # Hint: neg_count is the number of negative labels (0s)
    # Accuracy (best threshold) at a given threshold combines both error types:
    # TNR(t) = 1 - FPR(t)   (fraction of negative pairs correctly rejected)
    # ACC(t) = [ TPR(t) * pos_count + TNR(t) * neg_count ] / (pos_count + neg_count)
    # Since fpr/tpr are full arrays (one entry per threshold), this computes ACC(t)
    # elementwise across every threshold at once.
    tnr = 1 - fpr
    pos_count = np.sum(labels == 1)
    neg_count = np.sum(labels == 0)
    acc = (tpr * pos_count + tnr * neg_count) / (pos_count + neg_count)
    # Each entry in the acc array corresponds to accuracy at one specific decision threshold that roc_curve swept through. 
    # Some thresholds will be bad choices (e.g., a threshold so low that nearly everything gets called a "match," tanking TNR) — those aren't informative about your model's capability, they're just bad operating points. 
    # "Best-threshold accuracy" means: assume you get to pick the optimal cutoff after the fact, so you report the ceiling of what's achievable, not an average over good and bad threshold choices mixed together.
    acc = np.max(acc) * 100 
    
    # TPR @ specific FPRs: operating-point lookups, e.g. "what's my TPR if I only
    # tolerate a 0.1% false-accept rate?" Read directly off the interpolated curve.
   
    tpr_at_fpr = []
    if fpr_targets is not None:
        for fpr_val in fpr_targets:
            tpr_at_fpr.append(
                (f"TPR@FPR={fpr_val}", 100.0 * float(roc_interp(fpr_val)))
            )

    return {
        "ACC": acc,
        "EER": eer,
        "AUC": auc,
        "TPRs": tpr_at_fpr,
    }

# ============================================================
# Train and Validation Function
# ============================================================
def train_epoch(
    model,
    dataloader,
    optimizer,
    scaler,
    device,
    criterion,
):
    """
    Runs one training epoch.

    Args:
        model (nn.Module): Model to train
        dataloader (DataLoader): Training dataloader
        optimizer (Optimizer): Optimizer
        scaler (GradScaler): AMP gradient scaler
        device (torch.device): Training device
        criterion (callable): Loss function

    Returns:
        tuple: (avg_accuracy, avg_loss)
    """
    model.train()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    progress = tqdm(
        dataloader,
        desc="Train",
        dynamic_ncols=True,
        leave=False,
    )

    for images, labels in progress:
        optimizer.zero_grad(set_to_none=True)

        # Move data to device
        images = images.to(device, non_blocking=True)

        if isinstance(labels, (tuple, list)):
            # For mixup / cutmix style labels
            targets1, targets2, lam = labels
            labels = (
                targets1.to(device, non_blocking=True),
                targets2.to(device, non_blocking=True),
                lam,
            )
        else:
            labels = labels.to(device, non_blocking=True)

        # Forward pass (mixed precision)
        with torch.amp.autocast(device_type = 'cuda'):
            outputs = model(images)
            logits = outputs["out"]
            loss = criterion(logits, labels)

        # Backward + optimizer step (AMP-safe)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Metrics
        batch_loss = loss.item()
        loss_meter.update(batch_loss)

        with torch.no_grad():
            batch_acc = topk_accuracy(logits, labels, topk=(1,))[0].item()
            acc_meter.update(batch_acc)

        # Progress bar update
        progress.set_postfix(
            loss=f"{batch_loss:.4f} ({loss_meter.avg:.4f})",
            acc=f"{batch_acc:.2f}% ({acc_meter.avg:.2f}%)",
            lr=f"{optimizer.param_groups[0]['lr']:.6f}",
        )

    return acc_meter.avg, loss_meter.avg


@torch.no_grad()
def valid_epoch_cls(
    model,
    dataloader,
    device,
    criterion,
):
    """
    Runs one validation epoch for classification.

    Args:
        model (nn.Module): Trained model
        dataloader (DataLoader): Validation dataloader
        device (torch.device): Evaluation device
        criterion (callable): Loss function

    Returns:
        tuple: (avg_accuracy, avg_loss)
    """
    model.eval()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    progress = tqdm(
        dataloader,
        desc="Val (Cls)",
        dynamic_ncols=True,
        leave=False,
    )

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass (inference-only)
        outputs = model(images)
        logits = outputs["out"]
        loss = criterion(logits, labels)

        # Metrics
        batch_loss = loss.item()
        loss_meter.update(batch_loss)

        batch_acc = topk_accuracy(logits, labels, topk=(1,))[0].item()
        acc_meter.update(batch_acc)

        # Progress bar update
        progress.set_postfix(
            loss=f"{batch_loss:.4f} ({loss_meter.avg:.4f})",
            acc=f"{batch_acc:.2f}% ({acc_meter.avg:.2f}%)",
        )

    return acc_meter.avg, loss_meter.avg

gc.collect()  # These commands help you when you face CUDA OOM error
torch.cuda.empty_cache()

# ============================================================
# Verification Task
# ============================================================
@torch.no_grad()
def valid_epoch_ver(model, pair_dataloader, device, fpr_targets=None):
    """
    Runs one validation epoch for verification (image pairs).

    Args:
        model (nn.Module): Trained model
        pair_dataloader (DataLoader): DataLoader yielding (img1, img2, label) tuples
        device (torch.device): Evaluation device
        fpr_targets (list, optional): List of FPRs for TPR reporting

    Returns:
        dict: Verification metrics including ACC, EER, AUC, TPR@FPR
    """
    model.eval()
    scores = []
    match_labels = []

    progress = tqdm(
        pair_dataloader,
        desc="Val (Veri)",
        dynamic_ncols=True,
        leave=False,
    )

    for images1, images2, labels in progress:
        # Move data to device
        images1 = images1.to(device, non_blocking=True)
        images2 = images2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass
        images = torch.cat([images1, images2], dim=0)
        outputs = model(images)
        feats = F.normalize(outputs["feats"], dim=1)

        # Split features and compute similarity
        feats1, feats2 = feats.chunk(2, dim=0)
        similarity = F.cosine_similarity(feats1, feats2, dim=1)

        # Accumulate results
        scores.append(similarity.cpu().numpy())
        match_labels.append(labels.cpu().numpy())

        progress.update()

    # Concatenate batch-wise results
    scores = np.concatenate(scores)
    match_labels = np.concatenate(match_labels)

    # Default FPR targets if not provided
    if fpr_targets is None:
        fpr_targets = [1e-4, 5e-4, 1e-3, 5e-3, 5e-2]

    # Compute verification metrics
    metric_dict = verification_metrics(match_labels, scores, fpr_targets)

    # Optional: print metrics
    print("Verification Metrics:", metric_dict)

    return metric_dict

# ============================================================
# WandB
# ============================================================
wandb.login(key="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")  # API Key is in your wandb account, under settings (wandb.ai/settings)

# Create your wandb run
# run = wandb.init(
#     name=config['Experiment_name'],
#     project="HW2P2",
#     config=config
# )

# ============================================================
# Checkpointing and Loading Model
# ============================================================
# Ensure checkpoint directory exists
# Ensure checkpoint directory exists
checkpoint_dir = config.get("checkpoint_dir", "./checkpoints")
os.makedirs(checkpoint_dir, exist_ok=True)

def save_model(model, optimizer, scheduler, metrics, epoch, path):
    """
    Saves model, optimizer, scheduler, and training metrics to a checkpoint.

    Args:
        model (nn.Module): Model to save
        optimizer (Optimizer): Optimizer
        scheduler (LRScheduler): Learning rate scheduler
        metrics (dict): Dictionary of tracked metrics
        epoch (int): Current epoch
        path (str): Path to save checkpoint
    """
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "metrics": metrics,
            "epoch": epoch,
        },
        path,
    )
    print(f"Checkpoint saved at {path}")


def load_model(model, optimizer=None, scheduler=None, path="./checkpoint.pth", device=None):
    """
    Loads model, optimizer, scheduler, and metrics from a checkpoint.

    Args:
        model (nn.Module): Model to load weights into
        optimizer (Optimizer, optional): Optimizer to load state
        scheduler (LRScheduler, optional): Scheduler to load state
        path (str): Path to checkpoint file
        device (torch.device, optional): Device mapping for checkpoint

    Returns:
        tuple: model, optimizer, scheduler, epoch, metrics
    """
    map_location = device if device is not None else "cpu"
    checkpoint = torch.load(path, map_location=map_location)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    epoch = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})

    print(f"Checkpoint loaded from {path} (epoch {epoch})")
    return model, optimizer, scheduler, epoch, metrics

# ============================================================
# Experiments
# ============================================================
# if os.path.isfile(os.path.join(config["checkpoint_dir"], f"{config['Experiment_name']}_best_combined.pth")): 
#     model, optimizer, scheduler, epoch, metrics = load_model(model, optimizer, scheduler, os.path.join(config["checkpoint_dir"], f"{config['Experiment_name']}_best_combined.pth"))
#     start_epoch = epoch + 1
#     best_cls_acc = metrics.get('valid_cls_acc', 0.0)
#     best_ret_acc = metrics.get('valid_ret_acc', 0.0)
#     best_combined_score = metrics.get('valid_combined_score', 0.0)
# else:
#     start_epoch = 0
#     best_cls_acc = 0.0
#     best_ret_acc = 0.0
#     best_combined_score = 0.0

# # Training setup
# if __name__ == "__main__":
#     # Training setup
#     for epoch in range(start_epoch, config["epochs"]):
#         print(f"\n=== Epoch {epoch + 1}/{config['epochs']} ===")

#         curr_lr = optimizer.param_groups[0]["lr"]
#         # -----------------------------
#         # Train
#         # -----------------------------
#         train_cls_acc, train_loss = train_epoch(
#             model, cls_train_loader, optimizer, scaler, DEVICE, criterion
#         )
#         print(
#             f"Train | Cls Acc: {train_cls_acc:.4f}% | Loss: {train_loss:.4f} | LR: {curr_lr:.6f}"
#         )

#         metrics = {
#             "train_cls_acc": train_cls_acc,
#             "train_loss": train_loss,
#             "lr": curr_lr,
#         }

#         # -----------------------------
#         # Classification Validation
#         # -----------------------------
#         valid_cls_acc, valid_loss = valid_epoch_cls(
#             model, cls_val_loader, DEVICE, criterion
#         )

#         print(f"Val (Cls) | Acc: {valid_cls_acc:.4f}% | Loss: {valid_loss:.4f}")

#         metrics.update({
#             "valid_cls_acc": valid_cls_acc,
#             "valid_loss": valid_loss,
#         })

#         # -----------------------------
#         # Verification / Retrieval Validation
#         # -----------------------------
#         valid_ret_metrics = valid_epoch_ver(model, ver_val_loader, DEVICE)
#         valid_ret_acc = valid_ret_metrics["ACC"]
#         valid_eer = valid_ret_metrics["EER"]
#         print(f"Val (Veri) | ACC: {valid_ret_acc:.4f}% | EER: {valid_eer:.4f}%")
#         metrics.update({
#             "valid_ret_acc": valid_ret_acc,
#             "valid_eer": valid_eer,
#         })

#         # -----------------------------
#         # Combined Score Calculation
#         # -----------------------------
#         valid_combined_score = 0.5 * valid_cls_acc + 0.5 * (100.0 - valid_eer)
#         print(f"Val (Combined) | Score: {valid_combined_score:.4f}%")
#         metrics.update({
#             "valid_combined_score": valid_combined_score
#         })

#         # -----------------------------
#         # Log metrics
#         # -----------------------------
#         if "run" in globals() and run is not None:
#             run.log(metrics)

#         # -----------------------------
#         # Step scheduler
#         # Prepare LR for NEXT epoch
#         # -----------------------------
#         if scheduler is not None:
#             scheduler.step()

#         # -----------------------------
#         # Save checkpoints
#         # -----------------------------
#         checkpoint_path = os.path.join(config["checkpoint_dir"], f"{config['Experiment_name']}_last.pth")
#         save_model(model, optimizer, scheduler, metrics, epoch, checkpoint_path)
#         print(f"Saved last epoch model: {checkpoint_path}")

#         # Save best classification model
#         if valid_cls_acc >= best_cls_acc:
#             best_cls_acc = valid_cls_acc
#             best_cls_path = os.path.join(config["checkpoint_dir"], f"{config['Experiment_name']}_best_cls.pth")
#             save_model(model, optimizer, scheduler, metrics, epoch, best_cls_path)
#             if "wandb" in globals():
#                 wandb.save(best_cls_path)
#             print(f"Saved best classification model: {best_cls_path}")

#         # Save best retrieval model
#         if valid_ret_acc >= best_ret_acc:
#             best_ret_acc = valid_ret_acc
#             best_ret_path = os.path.join(config["checkpoint_dir"], f"{config['Experiment_name']}_best_ret.pth")
#             save_model(model, optimizer, scheduler, metrics, epoch, best_ret_path)
#             if "wandb" in globals():
#                 wandb.save(best_ret_path)
#             print(f"Saved best retrieval model: {best_ret_path}")

#         # Save best combined model
#         if valid_combined_score >= best_combined_score:
#             best_combined_score = valid_combined_score
#             best_combined_path = os.path.join(
#                 config["checkpoint_dir"], f"{config['Experiment_name']}_best_combined.pth"
#             )
#             save_model(
#                 model, optimizer, scheduler, metrics, epoch, best_combined_path
#             )
#             if "wandb" in globals():
#                 wandb.save(best_combined_path)

#             print(f"Saved best combined model: {best_combined_path}")


# ============================================================
# WandB Hyperparameter Sweep (Bayesian search)
# ============================================================
 
sweep_config = {
    'method': 'bayes'
}

metric = {
    'name': 'valid_combined_score',
    'goal': 'maximize'
}
sweep_config['metric'] = metric

# Optimizer type is dropped from the sweep: SGD+momentum and Adam-family optimizers
# want very different LR scales, so letting Bayesian search pick both jointly just
# wastes trials on mismatched (optimizer, lr) combos instead of actually tuning LR.
# SGD+momentum+cosine annealing is the standard recipe for a from-scratch ResNet, so
# it's fixed here and every trial spends its budget on the knobs that move
# valid_combined_score: learning_rate (highest leverage), weight_decay, and batch_size.
# Momentum is likewise fixed — tuning it yields little over the standard 0.9.
parameters_dict = {
    'learning_rate': {
        'distribution': 'log_uniform_values',
        'min': 2e-2,
        'max': 1e-1
    },
    'weight_decay': {
        'distribution': 'log_uniform_values',
        'min': 5e-4,
        'max': 2e-3
    },
    'batch_size': {
        'values': [256]
    },
    'momentum': {
        'value': 0.9
    },
    'epochs': {
        # Short per-trial budget — just enough to rank configs, not to fully train
        'value': 20
    }
}
sweep_config['parameters'] = parameters_dict

def train_sweep():
    # Start a new run for this trial; wandb.config is filled in by the sweep agent
    run = wandb.init()
    cfg = wandb.config

    torch.cuda.empty_cache()
    gc.collect()

    # Only the DataLoaders need rebuilding per trial, since batch_size is swept.
    # cls_train_dataset / cls_val_dataset / ver_val_dataset were already built once,
    # above, so re-decoding images from disk on every trial is avoided.
    trial_train_loader = torch.utils.data.DataLoader(
        dataset=cls_train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    trial_val_loader = torch.utils.data.DataLoader(
        dataset=cls_val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )
    trial_ver_loader = torch.utils.data.DataLoader(
        dataset=ver_val_dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    trial_model = Network(num_classes=config['num_classes']).to(DEVICE)
    trial_criterion = nn.CrossEntropyLoss()

    # Optimizer fixed to SGD+momentum (see rationale above) — only lr/weight_decay/
    # batch_size vary across trials now.
    trial_optimizer = torch.optim.SGD(
        trial_model.parameters(), lr=cfg.learning_rate,
        momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )

    trial_scheduler = optim.lr_scheduler.CosineAnnealingLR(trial_optimizer, T_max=cfg.epochs)
    trial_scaler = torch.amp.GradScaler(device='cuda')

    best_combined_score = 0.0  # init before the loop so the first epoch can always save

    for epoch in range(cfg.epochs):
        curr_lr = float(trial_optimizer.param_groups[0]['lr'])  # for logging only

        train_cls_acc, train_loss = train_epoch(
            trial_model, trial_train_loader, trial_optimizer, trial_scaler, DEVICE, trial_criterion
        )
        valid_cls_acc, valid_loss = valid_epoch_cls(
            trial_model, trial_val_loader, DEVICE, trial_criterion
        )
        valid_ret_metrics = valid_epoch_ver(trial_model, trial_ver_loader, DEVICE)
        valid_ret_acc = valid_ret_metrics['ACC']
        valid_eer = valid_ret_metrics['EER']

        # Same combined metric used in the final training loop below, so the
        # winning sweep config is directly comparable to full-length runs
        valid_combined_score = 0.5 * valid_cls_acc + 0.5 * (100.0 - valid_eer)

        metrics = {
            'train_cls_acc': train_cls_acc, 'train_loss': train_loss,
            'valid_cls_acc': valid_cls_acc, 'valid_loss': valid_loss,
            'valid_ret_acc': valid_ret_acc, 'valid_eer': valid_eer,
            'valid_combined_score': valid_combined_score, 'lr': curr_lr,
        }
        wandb.log(metrics)

        trial_scheduler.step()

        # Only save when this trial actually improves on itself
        if valid_combined_score > best_combined_score:
            best_combined_score = valid_combined_score
            sweep_ckpt_path = os.path.join(config['checkpoint_dir'], f"sweep_{run.id}.pth")
            save_model(trial_model, trial_optimizer, trial_scheduler, metrics, epoch, sweep_ckpt_path)
            print(f"New best trial score ({best_combined_score:.4f}) saved to {sweep_ckpt_path}")

    run.finish()  # close out this trial's run so the next one starts clean

    del trial_model, trial_optimizer, trial_scheduler, trial_scaler
    torch.cuda.empty_cache()
    gc.collect()

sweep_id = wandb.sweep(sweep_config, project="HW2P2")
# count = number of trials to run. Running this again later with the same sweep_id
# (e.g. from a different machine) resumes the same search instead of starting over.
# Dropping optimizer from the search shrank this to a 3-dimensional problem
# (learning_rate, weight_decay, batch_size), so fewer trials are needed to cover it
# well than the original 5-dimensional version.
# wandb.agent(sweep_id="tfj5x7iq", project="HW2P2", function=train_sweep, count=20, )
wandb.agent(sweep_id, project="HW2P2", function=train_sweep, count=20)