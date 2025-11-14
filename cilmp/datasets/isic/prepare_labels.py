import pandas as pd, json, os

root = "/media/data1/liaoby/my-program/cilmp/datasets/isic"
df = pd.read_csv(f"{root}/ISIC2018_Task3_Training_GroundTruth.csv")

# choose 1 (argmax) as label
mapping = df.set_index("image").idxmax(axis=1).to_dict()

with open(f"{root}/labels.json", "w") as f:
    json.dump(mapping, f, indent=2)

print("✅ labels.json saved")

