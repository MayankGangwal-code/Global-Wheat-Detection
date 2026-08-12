import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from models import fasterrcnn_resnet_fpn


# =========================
# Configuration
# =========================
CHECKPOINT = "checkpoints/fasterrcnn_resnet152_1024_fold1.pth"
IMG_DIR = "dataset/train"
CSV_FILE = "dataset/trainset.csv"
OUTPUT_DIR = "results/visualizations"

BACKBONE = "resnet152"
IMG_SIZE = 1024

CONF_THRESHOLD = 0.42
NMS_THRESHOLD = 0.56

NUM_IMAGES = 8
FOLD = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Load validation dataframe
# =========================
df = pd.read_csv(CSV_FILE)

valid_df = df[df["fold"] == FOLD].copy()

image_ids = valid_df["image_id"].unique().tolist()

random.seed(42)
random.shuffle(image_ids)
image_ids = image_ids[:NUM_IMAGES]

print(f"Validation images available: {len(valid_df['image_id'].unique())}")
print(f"Visualizing: {len(image_ids)} images")


# =========================
# Load model
# =========================
print("Loading model...")

model = fasterrcnn_resnet_fpn(
    backbone_name=BACKBONE,
    pretrained=False,
    pretrained_backbone=False
)

in_features = model.roi_heads.box_predictor.cls_score.in_features

model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features,
    2
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cuda",
    weights_only=False
)

model.load_state_dict(checkpoint)

del checkpoint

model = model.cuda()
model.eval()

print("Model loaded successfully.")


# =========================
# Visualization
# =========================
for image_id in image_ids:

    image_path = os.path.join(
        IMG_DIR,
        f"{image_id}.jpg"
    )

    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        continue

    # Original image
    image = Image.open(image_path).convert("RGB")

    image_np = np.array(image)
    image_tensor = torchvision.transforms.functional.to_tensor(image)
    image_tensor = image_tensor.cuda()

    # Prediction
    with torch.no_grad():
        output = model([image_tensor])[0]

    boxes = output["boxes"].detach().cpu()
    scores = output["scores"].detach().cpu()

    # Confidence filtering
    keep = scores >= CONF_THRESHOLD

    boxes = boxes[keep]
    scores = scores[keep]

    # NMS
    if len(boxes) > 0:
        keep_nms = torchvision.ops.nms(
            boxes,
            scores,
            NMS_THRESHOLD
        )

        boxes = boxes[keep_nms]
        scores = scores[keep_nms]

    # Draw predictions
    vis = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2BGR
    )

    for box, score in zip(boxes, scores):

        x1, y1, x2, y2 = box.int().tolist()

        cv2.rectangle(
            vis,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        label = f"wheat {score:.2f}"

        cv2.putText(
            vis,
            label,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    # Save
    output_path = os.path.join(
        OUTPUT_DIR,
        f"{image_id}_prediction.jpg"
    )

    cv2.imwrite(output_path, vis)

    print(
        f"{image_id}: "
        f"{len(boxes)} detections -> "
        f"{output_path}"
    )


print("\nVisualization complete.")
print(f"Results saved in: {OUTPUT_DIR}")
