import os
import pandas as pd

SPIKE_DIR = "dataset/SPIKE Dataset"
POSITIVE_DIR = os.path.join(SPIKE_DIR, "positive")
NEGATIVE_DIR = os.path.join(SPIKE_DIR, "negative")

rows = []

# Positive images
for file in os.listdir(POSITIVE_DIR):

    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_id = os.path.splitext(file)[0]

    bbox_file = os.path.join(
        POSITIVE_DIR,
        image_id + ".bboxes.tsv"
    )

    if not os.path.exists(bbox_file):
        print(f"WARNING: No bbox file for {file}")
        continue

    with open(bbox_file, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 4:
                continue

            xmin, ymin, xmax, ymax = map(float, parts[:4])

            rows.append({
                "image_id": image_id,
                "fold": 0,
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "isbox": True,
                "source": "SPIKE"
            })


# Negative images
for file in os.listdir(NEGATIVE_DIR):

    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_id = os.path.splitext(file)[0]

    rows.append({
        "image_id": image_id,
        "fold": 0,
        "xmin": 0,
        "ymin": 0,
        "xmax": 0,
        "ymax": 0,
        "isbox": False,
        "source": "SPIKE"
    })


# Create CSV
df = pd.DataFrame(rows)

output_path = "dataset/spike-wheat.csv"
df.to_csv(output_path, index=False)

print("=" * 60)
print("SPIKE CSV CREATED")
print("=" * 60)
print("Output:", output_path)
print("Rows:", len(df))
print("Images:", df["image_id"].nunique())
print("Bounding boxes:", df["isbox"].sum())
print("Negative images:", (~df["isbox"]).sum())
print()
print(df.head(10))
