"""
This code demonstrates the complete workflow for segmenting the left caudate nucleus, including training, inference, and evaluation.

Sample data for the left caudate nucleus is provided in this repository.
To perform segmentation on other anatomical structures (e.g., right caudate nucleus, left putamen, etc.),
simply modify the 'objective' parameter (target structure name) and prepare the corresponding data in the required format.
All other parts of the code remain unchanged.
For formal usage, set the training epochs to 500

Workflow steps:
    1. Train: Train the segmentation model on the specified structure.
    2. Infer: Use the trained model to predict segmentation results on the test set.
    3. Evaluate: Assess the prediction performance using standard metrics.

Example:
    objective = 'left_caudate_nucleus'

For other structures, change the 'objective' parameter and provide the appropriate data.
"""

import argparse
import glob
import logging
import os
import shutil
import sys
from sklearn.model_selection import KFold, train_test_split
import torch
import torch.nn as nn
from ignite.contrib.handlers import ProgressBar
from ignite.metrics import Loss
from torch.utils.tensorboard import SummaryWriter
import monai
import gc
import numpy as np
import nibabel as nib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from monai.apps import get_logger
from monai.handlers import CheckpointSaver, MeanDice, StatsHandler, ValidationHandler, from_engine, TensorBoardStatsHandler, TensorBoardImageHandler
from monai.transforms import (
    AsDiscreted,
    CastToTyped,
    LoadImaged,
    Orientationd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    ScaleIntensityRanged,
    Spacingd,
    SpatialPadd,
    NormalizeIntensityd,
    EnsureChannelFirstd,
    RandRotate90d,
    RandShiftIntensityd,
    RandAdjustContrastd,
    MapTransform,
    RandSpatialCropd
)

class CopyPred(MapTransform):
    def __init__(self, keys=("pred",), allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
    def __call__(self, data):
        data["pred_backup"] = data["pred"].clone()
        return data

def get_xforms(mode="train", keys=("image", "label")):
    if mode == "numpy":
        xforms = [
            NormalizeIntensityd(keys="image"),
            RandSpatialCropd(keys, roi_size=(64, 64, 64), random_center=True, random_size=False),
        ]
    elif mode == "infer":
        xforms = [
            LoadImaged(keys, ensure_channel_first=True, image_only=True),
            NormalizeIntensityd(keys="image"),
        ]
    else:
        xforms = [
            LoadImaged(keys, ensure_channel_first=True, image_only=True),
            NormalizeIntensityd(keys="image"),
            SpatialPadd(keys, spatial_size=(64,64,64), mode="constant"),
            RandSpatialCropd(keys, roi_size=(64, 64, 64), random_center=True, random_size=False),
        ]
    if mode == "train":
        xforms.extend([
            RandFlipd(keys=keys, prob=0.2, spatial_axis=[0]),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=[1]),
            RandFlipd(keys=keys, prob=0.2, spatial_axis=[2]),
            RandRotate90d(keys=keys, prob=0.2, max_k = 3),
            RandGaussianNoised(keys="image", prob=0.3, mean=0, std = 0.1),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
            RandAdjustContrastd(keys="image", gamma=(0.7,1.3),prob=0.3)
        ])
        dtype = (torch.float32, torch.uint8)
    if mode == "val":
        dtype = (torch.float32, torch.uint8)
    if mode == "infer":
        dtype = (torch.float32,)
    if mode == "numpy":
        dtype = (torch.float32,)
    xforms.extend([CastToTyped(keys, dtype=dtype)])
    return monai.transforms.Compose(xforms)

def get_net():
    num_classes = 2
    net = monai.networks.nets.BasicUNet(
        spatial_dims = 3,
        in_channels = 53,
        out_channels = num_classes,
        features = (32,32,64,128,256,32),
        dropout=0.2
    )
    return net

def get_inferer(_mode=None):
    """returns a sliding window inference instance."""
    patch_size = (64, 64, 64)
    sw_batch_size, overlap = 2, 0.5
    inferer = monai.inferers.SlidingWindowInferer(
        roi_size=patch_size,
        sw_batch_size=sw_batch_size,
        overlap=overlap,
        mode="gaussian",
        padding_mode="replicate",
    )
    return inferer

class DiceCELoss(nn.Module):
    """Dice and Xentropy loss"""

    def __init__(self):
        super().__init__()
        self.dice = monai.losses.DiceLoss(to_onehot_y=True, softmax=True)
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, y_pred, y_true):
        dice = self.dice(y_pred, y_true)
        # CrossEntropyLoss target needs to have shape (B, D, H, W)
        # Target from pipeline has shape (B, 1, D, H, W)
        cross_entropy = self.cross_entropy(y_pred, torch.squeeze(y_true, dim=1).long())
        return dice + cross_entropy

import os
import glob
import torch
import gc
from sklearn.model_selection import KFold
from concurrent.futures import ProcessPoolExecutor

import os
import glob
import torch
import gc
from sklearn.model_selection import KFold
from concurrent.futures import ProcessPoolExecutor

import os
import glob
import torch
import gc
from sklearn.model_selection import KFold
from concurrent.futures import ProcessPoolExecutor

def train_cross(train_feature_folder, train_label_folder, model_folder, fold_num = 9):
    images = sorted(glob.glob(os.path.join(train_feature_folder, "*.nii.gz")))
    labels = sorted(glob.glob(os.path.join(train_label_folder, "*.nii.gz")))
    if len(images) != len(labels):
        raise ValueError("Training features and labels must have matching counts")
    kf = KFold(n_splits=fold_num, shuffle=True, random_state=42)
    for fold, (train_indices, val_indices) in enumerate(kf.split(images)):
        print(f"Fold {fold + 1}/{kf.n_splits}")
        train_images = [images[i] for i in train_indices]
        val_images = [images[i] for i in val_indices]
        train_labels = [labels[i] for i in train_indices]
        val_labels = [labels[i] for i in val_indices]
        model_save_dir = f"{model_folder}/{fold}"
        os.makedirs(model_save_dir, exist_ok=True)
        train(train_images, train_labels, val_images, val_labels, model_save_dir)
        torch.cuda.empty_cache()
        gc.collect()

def train(train_images, train_labels, val_images, val_labels, model_folder):
    get_logger("train_log")

    amp = True
    keys = ("image", "label")
    n_train = len(train_images)
    n_val = len(val_images)

    train_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(train_images, train_labels)]
    val_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(val_images, val_labels)]

    batch_size = 10
    train_transforms = get_xforms("train", keys)
    train_ds = monai.data.Dataset(data=train_files, transform=train_transforms)
    train_loader = monai.data.DataLoader(
        train_ds,
        batch_size = batch_size,
        shuffle=True,
        num_workers = 10,
        pin_memory=torch.cuda.is_available(),
    )

    val_transforms = get_xforms("val", keys)
    val_ds = monai.data.Dataset(data=val_files, transform=val_transforms)
    val_loader = monai.data.DataLoader(
        val_ds,
        batch_size = 10,
        num_workers = 10,
        pin_memory = torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = get_net().to(device)
    max_epochs, lr, momentum = 1, 1e-4, 0.95 # set max_epochs to 500 for formal train step
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss = monai.losses.DiceLoss(to_onehot_y=True, softmax=True)
    loss_val = monai.losses.DiceLoss(to_onehot_y=False, softmax=True)

    val_post_transform = monai.transforms.Compose([
        CopyPred(keys=("pred"),),
        AsDiscreted(keys=("pred", "label"), argmax=(True, False), to_onehot=2)]
    )

    val_handlers = [
        ProgressBar(),
        StatsHandler(name="train_log", output_transform=lambda x: None),
        TensorBoardStatsHandler(log_dir=f"{model_folder}/logs", output_transform=lambda x: None),
        TensorBoardImageHandler(
            log_dir=f"{model_folder}/logs",
            batch_transform=from_engine(["image", "label"]),
            output_transform=from_engine(["pred"]),
        ),
        CheckpointSaver(save_dir=f"{model_folder}", save_dict={"net": net}, save_key_metric=True),
    ]

    evaluator = monai.engines.SupervisedEvaluator(
        device=device,
        val_data_loader=val_loader,
        network=net,
        inferer=get_inferer(),
        postprocessing=val_post_transform,
        key_val_metric={
            "val_mean_dice": MeanDice(include_background=False, output_transform=from_engine(["pred", "label"]))
        },
        additional_metrics={"val_loss": Loss(loss_fn=loss_val, output_transform=from_engine(["pred_backup", "label"]))},

        val_handlers=val_handlers,
        amp=amp,
    )

    # evaluator as an event handler of the trainer
    train_handlers = [
        ValidationHandler(validator=evaluator, interval=1, epoch_level=True),
        StatsHandler(name="train_log", tag_name="train_loss", output_transform=from_engine(["loss"], first=True)),
        TensorBoardStatsHandler(log_dir=f"{model_folder}/logs", tag_name="train_loss", output_transform=from_engine(["loss"], first=True)),
    ]
    trainer = monai.engines.SupervisedTrainer(
        device=device,
        max_epochs=max_epochs,
        train_data_loader=train_loader,
        network=net,
        optimizer=opt,
        loss_function=loss,
        inferer=get_inferer(),
        train_handlers=train_handlers,
        amp=amp,
    )
    trainer.run()

def load_prediction(file_path):
    img = nib.load(file_path)
    return img.get_fdata(), img.affine, img.header

def save_prediction(data, affine, header, output_path):
    img = nib.Nifti1Image(data, affine, header)
    nib.save(img, output_path)

def majority_vote(predictions):
    reshaped_predictions = predictions.reshape(-1, predictions.shape[-1])
    voted_results = [Counter(votes.tolist()).most_common(1)[0][0] for votes in reshaped_predictions]
    return np.array(voted_results).reshape(predictions.shape[:-1])

def infer(test_feature_folder, model_folder, prediction_folder="predictions"):
    with TemporaryDirectory(prefix="dbrainseg-structure-") as work:
        fold_num = 9
        for i in range(fold_num):
            new_model_folder = f"{model_folder}/{i}"
            ckpts = sorted(glob.glob(os.path.join(new_model_folder, "*.pt")))
            if not ckpts:
                raise FileNotFoundError(f"No .pt checkpoint in {new_model_folder}")
            ckpt = ckpts[-1]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            net = get_net().to(device)
            net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            net.eval()

            image_folder = os.path.abspath(test_feature_folder)
            images = sorted(glob.glob(os.path.join(image_folder, "*.nii.gz")))
            if not images:
                raise FileNotFoundError(f"No .nii.gz features in {image_folder}")
            infer_files = [{"image": img} for img in images]

            keys = ("image",)
            infer_transforms = get_xforms("infer", keys)
            infer_ds = monai.data.Dataset(data = infer_files, transform = infer_transforms)
            infer_loader = monai.data.DataLoader(
                infer_ds,
                batch_size = 1,
                num_workers = 2,
                pin_memory=torch.cuda.is_available(),
            )
            inferer = get_inferer()
            new_prediction_folder = os.path.join(work, str(i))
            saver = monai.transforms.SaveImage(output_dir=new_prediction_folder, mode="nearest", resample=True, separate_folder=False, output_postfix="trans")
            with torch.no_grad():
                for infer_data in infer_loader:
                    preds = inferer(infer_data[keys[0]].to(device), net)
                    preds = (preds.argmax(dim=1, keepdims=True)).float()
                    for p in preds:
                        saver(p)
        if not os.path.exists(prediction_folder):
            os.makedirs(prediction_folder)
        folds = [f for f in sorted(os.listdir(work))]
        subjects = os.listdir(os.path.join(work, folds[0]))
        for subject in subjects:
            subject_predictions = []
            for fold in folds:
                file_path = os.path.join(work, fold, subject)
                prediction, affine, header = load_prediction(file_path)
                subject_predictions.append(prediction)

            stacked_predictions = np.stack(subject_predictions, axis=0)
            fused_prediction = majority_vote(stacked_predictions.transpose((1, 2, 3, 0)))
            output_file_path = os.path.join(prediction_folder, subject)
            save_prediction(fused_prediction, affine, header, output_file_path)

import os
import glob
import csv
import numpy as np

def eva(prediction_folder, label_folder, output_csv):
    from evaluate import evaluate
    label_files = sorted(glob.glob(os.path.join(label_folder, "*.nii.gz")))
    prediction_files = sorted(glob.glob(os.path.join(prediction_folder, "*_trans.nii.gz")))

    if not label_files or len(label_files) != len(prediction_files):
        raise ValueError("Evaluation labels and predictions must have matching nonzero counts")

    dice_scores = []
    hd95_distances = []
    pvd_scores = []
    results = []

    for label_file, pred_file in zip(label_files, prediction_files):
        dice, hd95, PVD = evaluate(label_file, pred_file, 1, 1)
        dice_scores.append(dice)
        hd95_distances.append(hd95)
        pvd_scores.append(PVD)
        results.append({
            "Label File": os.path.basename(label_file),
            "Prediction File": os.path.basename(pred_file),
            "Dice": dice,
            "HD95": hd95,
            "PVD": PVD
        })

    with open(output_csv, mode='w', newline='') as csvfile:
        fieldnames = ["Label File", "Prediction File", "Dice", "HD95", "PVD"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"Results saved to {output_csv}")

DSEG_LABEL = {
    "left_lateral_ventricle": 1,
    "right_lateral_ventricle": 2,
    "3rd_ventricle": 4,
    "4th_ventricle": 5,
    "left_accumbens": 7,
    "right_accumbens": 8,
    "left_caudate": 9,
    "right_caudate": 10,
    "left_putamen": 11,
    "right_putamen": 12,
    "left_pallidum": 13,
    "right_pallidum": 14,
    "brainstem": 15,
    "left_thalamus": 16,
    "right_thalamus": 17,
    "left_hippocampus": 20,
    "right_hippocampus": 21,
    "left_amygdala": 22,
    "right_amygdala": 23,
    "left_cerebellum_gm": 29,
    "right_cerebellum_gm": 30,
    "left_cerebellum_wm": 31,
    "right_cerebellum_wm": 32,
}


def main():
    parser = argparse.ArgumentParser(description="Train, run, or evaluate a structure model.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    for option in ("features", "labels", "models"):
        training.add_argument(f"--{option}", type=Path, required=True)
    inference = commands.add_parser("infer")
    for option in ("features", "models", "output"):
        inference.add_argument(f"--{option}", type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    for option in ("predictions", "labels", "output"):
        evaluation.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        args.models.mkdir(parents=True, exist_ok=True)
        train_cross(args.features, args.labels, args.models)
    elif args.command == "infer":
        infer(args.features, args.models, args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        eva(args.predictions, args.labels, args.output)


if __name__ == "__main__":
    main()
