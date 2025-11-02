from sklearn.datasets import load_breast_cancer
import pandas as pd

# Load dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Save
df.to_csv('breast_cancer.csv', index=False)
print(f"Dataset created: {df.shape[0]} samples, {df.shape[1]-1} features")