import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib
import os

print("📁 Checking for dataset...")

# Check if file exists
if not os.path.exists('creditcard.csv'):
    print("❌ ERROR: 'creditcard.csv' not found in the current directory.")
    input("Press Enter to exit...")
    exit()

# Load dataset
print("📊 Loading dataset...")
df = pd.read_csv('creditcard.csv')

# Check shape
print(f"✅ Dataset loaded. Shape: {df.shape}")

# Check for required columns
required_columns = [col for col in df.columns if col != 'Class']
if 'Class' not in df.columns:
    print("❌ ERROR: 'Class' column (target) not found in CSV.")
    input("Press Enter to exit...")
    exit()

# OPTIONAL: Reduce dataset size before SMOTE
print("🔽 Reducing dataset for faster training...")
df_small = df.sample(n=20000, random_state=42)  # Sample 20,000 rows

X = df_small.drop('Class', axis=1)
y = df_small['Class']

# Normalize
print("🔄 Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Balance classes
print("⚖️ Applying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

# Split data
print("✂️ Splitting into train/test...")
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.3, random_state=42
)

# Train model with fewer trees, no parallelism
print("🚀 Training Random Forest model (light)...")
model = RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=42)
model.fit(X_train, y_train)

# Save model and scaler
print("💾 Saving model and scaler...")
joblib.dump(model, 'fraud_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("✅ Done! Model and scaler saved successfully as 'fraud_model.pkl' and 'scaler.pkl'")
input("Press Enter to exit...")
