import pandas as pd

# Load your dataset
df = pd.read_csv("data/Blood_samples_dataset_balanced_2(f)_cleaned.csv")

# Keep only the first 24 columns (i.e., drop 25th and onward)
df = df.iloc[:, :25]

# Save the updated dataset
df.to_csv("Blood_samples_dataset_balanced_2(f)_cleaned_trimmed.csv", index=False)

print("Columns from 25 onward removed successfully!")
