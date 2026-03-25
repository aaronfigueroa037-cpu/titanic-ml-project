import pandas as pd
from sklearn.cluster import KMeans

# Load dataset (LOCAL FILE)
df = pd.read_csv("titanic.csv")

# Select features (no 'Survived' because unsupervised)
df = df[['Pclass', 'Age', 'Fare']]

# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Create model
kmeans = KMeans(n_clusters=2, random_state=42)

# Fit model
df['Cluster'] = kmeans.fit_predict(df)

# Show results
print(df.head())

# Show how many in each cluster
print("\nCluster Counts:")
print(df['Cluster'].value_counts())
