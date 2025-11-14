import os, json, pandas as pd, random

csv_file = "ISIC2018_Task3_Training_GroundTruth.csv"
output_json = "split_isic.json"

df = pd.read_csv(csv_file)

# one-hot columns
label_cols = ['MEL','NV','BCC','AKIEC','BKL','DF','VASC']

# map one-hot columns to readable names
class_map = {
    'MEL': 'Melanoma',
    'NV': 'Melanocytic nevus',
    'BCC': 'Basal cell carcinoma',
    'AKIEC': 'Actinic keratosis',
    'BKL': 'Benign keratosis',
    'DF': 'Dermatofibroma',
    'VASC': 'Vascular lesion'
}

# assign numeric class index
class_to_idx = {v: i for i, v in enumerate(class_map.values())}

samples = []

for _, row in df.iterrows():
    img = row['image'] + ".jpg"
    label_onehot = row[label_cols].tolist()
    onehot_idx = label_onehot.index(1)  # which column is 1
    col_name = label_cols[onehot_idx]   # like 'NV'
    class_name = class_map[col_name]    # like 'Melanocytic nevus'
    class_idx = class_to_idx[class_name]  # int id
    samples.append((img, class_idx, class_name))

# shuffle + split
random.seed(1)
random.shuffle(samples)

n = len(samples)
train = samples[:int(0.8*n)]
val = samples[int(0.8*n):int(0.9*n)]
test = samples[int(0.9*n):]

split = {"train": train, "val": val, "test": test}

with open(output_json, "w") as f:
    json.dump(split, f, indent=2)

print(f"✅ split_isic.json created successfully")
