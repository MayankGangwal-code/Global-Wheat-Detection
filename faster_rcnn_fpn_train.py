import argparse
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import random

import torch
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SequentialSampler, RandomSampler

from models import fasterrcnn_resnet_fpn
from warmup_scheduler import GradualWarmupScheduler
from dataset import WheatDataset
from evaluation import calculate_final_score

import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (8192, rlimit[1]))

import warnings
warnings.filterwarnings("ignore")


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

parser.add_argument(
    "--backbone",
    default="resnet152",
    type=str,
    choices=["resnet50", "resnet101", "resnet152"]
)

parser.add_argument("--img-size", default=1024, type=int)
parser.add_argument("--batch-size", default=20, type=int)
parser.add_argument("--workers", default=16, type=int)
parser.add_argument("--warm-epochs", default=20, type=int)
parser.add_argument("--epochs", default=100, type=int)
parser.add_argument("--patience", default=40, type=int)
parser.add_argument("--folds", nargs="+", type=int)
parser.add_argument("--init_lr", default=5e-3, type=float)
parser.add_argument("--warmup-factor", default=10, type=int)

args = parser.parse_args()

print(args)

torch.backends.cudnn.benchmark = True


# ============================================================
# AVERAGE METER
# ============================================================

class AverageMeter(object):

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ============================================================
# COLLATE FUNCTION
# ============================================================

def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# SAFE MIXUP
# ============================================================

def safe_mixup(images, targets, probability=0.5):

    # Randomly decide whether to use MixUp
    if random.random() > probability:
        return images, targets

    # --------------------------------------------------------
    # IMPORTANT:
    # Faster R-CNN supports variable image sizes.
    # torch.stack() does NOT.
    #
    # Therefore MixUp is only performed when every image
    # in this batch has exactly the same shape.
    # --------------------------------------------------------

    shapes = [tuple(image.shape) for image in images]

    if len(set(shapes)) != 1:
        return images, targets

    # All images have the same shape -> safe to stack
    images_tensor = torch.stack(images).cuda(non_blocking=True)

    batch_size = images_tensor.size(0)

    shuffle_indices = torch.randperm(
        batch_size,
        device=images_tensor.device
    )

    lam = np.clip(
        np.random.beta(1.0, 1.0),
        0.35,
        0.65
    )

    mixed_images = (
        lam * images_tensor
        + (1.0 - lam) * images_tensor[shuffle_indices]
    )

    mixed_targets = []

    for i in range(batch_size):

        si = shuffle_indices[i].item()

        if i == si:

            target = {
                "boxes": targets[i]["boxes"],
                "labels": targets[i]["labels"],
                "area": targets[i]["area"],
                "iscrowd": targets[i]["iscrowd"]
            }

        else:

            target = {
                "boxes": torch.cat(
                    [
                        targets[i]["boxes"],
                        targets[si]["boxes"]
                    ],
                    dim=0
                ),

                "labels": torch.cat(
                    [
                        targets[i]["labels"],
                        targets[si]["labels"]
                    ],
                    dim=0
                ),

                "area": torch.cat(
                    [
                        targets[i]["area"],
                        targets[si]["area"]
                    ],
                    dim=0
                ),

                "iscrowd": torch.cat(
                    [
                        targets[i]["iscrowd"],
                        targets[si]["iscrowd"]
                    ],
                    dim=0
                )
            }

        mixed_targets.append(target)

    # Convert back to list of individual images
    mixed_images = [
        image for image in mixed_images
    ]

    return mixed_images, mixed_targets


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    df = pd.read_csv("dataset/trainset.csv")

    wheat2017_df = pd.read_csv("dataset/wheat2017.csv")
    wheat2017_df = wheat2017_df[
        [
            "image_id",
            "fold",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "isbox",
            "source"
        ]
    ].reset_index(drop=True)

    spike_df = pd.read_csv("dataset/spike-wheat.csv")
    spike_df = spike_df[
        [
            "image_id",
            "fold",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "isbox",
            "source"
        ]
    ].reset_index(drop=True)

    # --------------------------------------------------------
    # FOLDS
    # --------------------------------------------------------

    if args.folds is None:
        raise ValueError(
            "Please specify folds, for example: --folds 1"
        )

    for fold in args.folds:

        print("\n" + "=" * 70)
        print("STARTING FOLD:", fold)
        print("=" * 70)

        valid_df = df.loc[df["fold"] == fold]

        train_df = df.loc[
            ~df.index.isin(valid_df.index)
        ]

        valid_df = valid_df.loc[
            valid_df["isbox"] == True
        ].reset_index(drop=True)

        # ----------------------------------------------------
        # WARM DATASET
        # ----------------------------------------------------

        warm_df = pd.concat(
            [
                train_df,
                wheat2017_df,
                spike_df
            ],
            ignore_index=True
        ).sample(
            frac=1
        ).reset_index(drop=True)

        # ----------------------------------------------------
        # TRAIN DATASET
        # ----------------------------------------------------

        train_df = pd.concat(
            [
                train_df,
                wheat2017_df
            ],
            ignore_index=True
        ).sample(
            frac=1
        ).reset_index(drop=True)

        # ----------------------------------------------------
        # DATASETS
        # ----------------------------------------------------

        warm_dataset = WheatDataset(
            df=warm_df,
            img_size=args.img_size,
            mode="train",
            network="FasterRCNN"
        )

        train_dataset = WheatDataset(
            df=train_df,
            img_size=args.img_size,
            mode="train",
            network="FasterRCNN"
        )

        valid_dataset = WheatDataset(
            df=valid_df,
            img_size=args.img_size,
            mode="valid",
            network="FasterRCNN"
        )

        # ----------------------------------------------------
        # WARM LOADER
        # ----------------------------------------------------

        warm_loader = DataLoader(
            warm_dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(warm_dataset),
            pin_memory=False,
            drop_last=True,
            num_workers=args.workers,
            collate_fn=collate_fn
        )

        # ----------------------------------------------------
        # TRAIN LOADER
        # ----------------------------------------------------

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(train_dataset),
            pin_memory=False,
            drop_last=True,
            num_workers=args.workers,
            collate_fn=collate_fn
        )

        # ----------------------------------------------------
        # VALIDATION LOADER
        #
        # Batch size 1 is safest for validation because your
        # dataset can contain variable image dimensions.
        # ----------------------------------------------------

        valid_loader = DataLoader(
            valid_dataset,
            batch_size=1,
            shuffle=False,
            sampler=SequentialSampler(valid_dataset),
            pin_memory=False,
            num_workers=args.workers,
            collate_fn=collate_fn
        )

        print(
            "WARM: {} | TRAIN: {} | VALID: {}".format(
                len(warm_loader.dataset),
                len(train_loader.dataset),
                len(valid_loader.dataset)
            )
        )

        # ----------------------------------------------------
        # PATHS
        # ----------------------------------------------------

        CHECKPOINT = (
            "checkpoints/"
            "fasterrcnn_{}_{}_fold{}.pth"
            .format(
                args.backbone,
                args.img_size,
                fold
            )
        )

        LAST_CHECKPOINT = (
            "checkpoints/"
            "fasterrcnn_{}_{}_fold{}_last.pth"
            .format(
                args.backbone,
                args.img_size,
                fold
            )
        )
        LOG = (
            "logs/"
            "fasterrcnn_{}_{}_fold{}.csv"
            .format(
                args.backbone,
                args.img_size,
                fold
            )
        )

        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        model = fasterrcnn_resnet_fpn(
            backbone_name=args.backbone,
            pretrained=True,
            pretrained_backbone=True
        )

        in_features = (
            model.roi_heads
            .box_predictor
            .cls_score
            .in_features
        )

        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            2
        )

        model = model.cuda()

        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        params = [
            p for p in model.parameters()
            if p.requires_grad
        ]

        optimizer = torch.optim.SGD(
            params,
            lr=args.init_lr / args.warmup_factor,
            momentum=0.9,
            weight_decay=0.0005
        )

        # ----------------------------------------------------
        # SCHEDULER
        # ----------------------------------------------------

        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            args.epochs - 1
        )

        scheduler = GradualWarmupScheduler(
            optimizer,
            multiplier=args.warmup_factor,
            total_epoch=1,
            after_scheduler=scheduler_cosine
        )

        # ----------------------------------------------------
        # TRAINING VARIABLES
        # ----------------------------------------------------

        ap_max = 0.0
        pat = 0

        start_epoch = 0

        # ----------------------------------------------------
        # RESUME FROM LAST CHECKPOINT IF AVAILABLE
        # ----------------------------------------------------

        if os.path.isfile(LAST_CHECKPOINT):

            print(
                "\nLAST CHECKPOINT FOUND:"
            )
            print(LAST_CHECKPOINT)

            checkpoint = torch.load(
                LAST_CHECKPOINT,
                map_location="cuda"
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            start_epoch = checkpoint["epoch"] + 1

            ap_max = checkpoint.get(
                "ap_max",
                0.0
            )

            pat = checkpoint.get(
                "pat",
                0
            )

            print(
                "RESUMING FROM EPOCH:",
                start_epoch
            )

            print(
                "BEST AP:",
                ap_max
            )

        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        if not os.path.isfile(LOG):

            log_file = open(
                LOG,
                "a"
            )

            log_file.write(
                "Epoch, lr, loss, ap\n"
            )

            log_file.close()

        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        loss_hist = AverageMeter()

        # ====================================================
        # EPOCH LOOP
        # ====================================================

        for epoch in range(
            start_epoch,
            args.epochs
        ):

            scheduler.step(epoch)

            loss_hist.reset()

            model.train()

            # ------------------------------------------------
            # WARMUP / TRAIN DATA
            # ------------------------------------------------

            if epoch < args.warm_epochs:
                loop = tqdm(warm_loader)
            else:
                loop = tqdm(train_loader)

            # ------------------------------------------------
            # BATCH LOOP
            # ------------------------------------------------

            for images, targets in loop:

                # --------------------------------------------
                # SAFE MIXUP
                # --------------------------------------------

                if epoch >= args.warm_epochs:

                    images, targets = safe_mixup(
                        images,
                        list(targets),
                        probability=0.5
                    )

                # --------------------------------------------
                # MOVE TO GPU
                # --------------------------------------------

                images = [
                    image.cuda(non_blocking=True)
                    for image in images
                ]

                targets = [
                    {
                        k: v.cuda(non_blocking=True)
                        for k, v in t.items()
                    }
                    for t in targets
                ]

                # --------------------------------------------
                # FORWARD
                # --------------------------------------------

                optimizer.zero_grad(
                    set_to_none=True
                )

                loss_dict = model(
                    images,
                    targets
                )

                losses = sum(
                    loss for loss in loss_dict.values()
                )

                # --------------------------------------------
                # SAFETY CHECK
                # --------------------------------------------

                if not torch.isfinite(losses):

                    print(
                        "\nWARNING: Non-finite loss detected."
                    )

                    continue

                if losses.item() == 0:

                    print(
                        "\nWARNING: Zero loss detected."
                    )

                    continue

                # --------------------------------------------
                # BACKWARD
                # --------------------------------------------

                losses.backward()

                optimizer.step()

                loss_hist.update(
                    losses.detach().item(),
                    len(images)
                )

                loop.set_description(
                    "Epoch {:03d}/{:03d} | LR: {:.5f}".format(
                        epoch + 1,
                        args.epochs,
                        optimizer.param_groups[0]["lr"]
                    )
                )

                loop.set_postfix(
                    loss=loss_hist.avg
                )

            # ------------------------------------------------
            # TRAIN LOSS
            # ------------------------------------------------

            train_loss = loss_hist.avg

            # =================================================
            # VALIDATION
            # =================================================

            model.eval()

            all_predictions = []

            for images, targets in tqdm(
                valid_loader,
                desc="Validation"
            ):

                images = [
                    image.cuda(non_blocking=True)
                    for image in images
                ]

                with torch.no_grad():

                    outputs = model(images)

                for t, o in zip(
                    targets,
                    outputs
                ):

                    boxes = (
                        o["boxes"]
                        .data
                        .cpu()
                        .numpy()
                    )

                    boxes = boxes.clip(
                        min=0,
                        max=args.img_size - 1
                    )

                    scores = (
                        o["scores"]
                        .data
                        .cpu()
                        .numpy()
                    )

                    all_predictions.append(
                        {
                            "pred_boxes":
                                boxes.astype(int),

                            "scores":
                                scores,

                            "gt_boxes":
                                t["boxes"]
                                .cpu()
                                .numpy()
                                .astype(int)
                        }
                    )

            # ------------------------------------------------
            # AP
            # ------------------------------------------------

            ap = calculate_final_score(
                all_predictions,
                score_threshold=0.5
            )

            print(
                "\nEpoch {:03d} COMPLETE | "
                "Train loss: {:.5f} | "
                "Val AP: {:.5f}".format(
                    epoch + 1,
                    train_loss,
                    ap
                )
            )

            # ------------------------------------------------
            # LOG
            # ------------------------------------------------

            log_file = open(
                LOG,
                "a"
            )

            log_file.write(
                "{}, {:.5f}, {:.5f}, {:.5f}\n".format(
                    epoch,
                    optimizer.param_groups[0]["lr"],
                    train_loss,
                    ap
                )
            )

            log_file.close()

            # =================================================
            # SAVE BEST MODEL
            # =================================================

            if ap > ap_max:

                print(
                    "Validation AP improved "
                    "from {:.5f} to {:.5f}".format(
                        ap_max,
                        ap
                    )
                )

                print(
                    "Saving BEST model to:"
                )

                print(
                    CHECKPOINT
                )

                ap_max = ap

                pat = 0

                torch.save(
                    model.state_dict(),
                    CHECKPOINT
                )

            else:

                pat += 1

            # =================================================
            # SAVE LAST CHECKPOINT
            # =================================================

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "ap_max":
                        ap_max,

                    "pat":
                        pat
                },
                LAST_CHECKPOINT
            )

            print(
                "Last checkpoint saved:"
            )

            print(
                LAST_CHECKPOINT
            )

            # =================================================
            # EARLY STOPPING
            # =================================================

            if pat >= args.patience:

                print(
                    "\nEarly stopping."
                )

                break

            # ------------------------------------------------
            # FINAL EPOCH
            # ------------------------------------------------

            if epoch == args.epochs - 1:

                print(
                    "\nTRAINING COMPLETED."
                )

                break

        print(
            "\n" + "=" * 70
        )

        print(
            "FOLD {} FINISHED".format(
                fold
            )
        )

        print(
            "BEST VALIDATION AP: {:.5f}".format(
                ap_max
            )
        )

        print(
            "BEST MODEL:"
        )

        print(
            CHECKPOINT
        )

        print(
            "LAST CHECKPOINT:"
        )

        print(
            LAST_CHECKPOINT
        )

        print(
            "=" * 70
        )
