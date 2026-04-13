import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("data/salaries.csv")

# Clean column names (important for Kaggle datasets)
df.columns = df.columns.str.strip()

# Select relevant columns
df = df[['Age', 'Gender', 'Education Level', 'Years of Experience', 'Salary']]

# Handle missing values
df.dropna(inplace=True)

# Encode categorical variables
le_gender = LabelEncoder()
le_edu = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])
df['Education Level'] = le_edu.fit_transform(df['Education Level'])

# Features and target
X = df[['Age', 'Gender', 'Education Level', 'Years of Experience']]
y = df['Salary']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Save everything
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
pickle.dump(le_gender, open('le_gender.pkl', 'wb'))
pickle.dump(le_edu, open('le_edu.pkl', 'wb'))

print("Model trained using salaries.csv and saved!")