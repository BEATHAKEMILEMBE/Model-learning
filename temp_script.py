import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.preprocessing import StandardScaler

# Load data
data = pd.read_csv('diabetes.csv', delimiter=',')

# Prepare features and target
x = data.drop('Outcome', axis=1)
y = data['Outcome']

# Standardize
scaler = StandardScaler()
scaler.fit(x)
standardized_data = scaler.transform(x)
x = standardized_data
y = data['Outcome']

# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=2, stratify=y)

# Print shapes
print(x.shape)
print(x_train.shape)
print(y_test.shape)
