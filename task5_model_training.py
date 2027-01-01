
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

# Load dataset
df = pd.read_csv("churn.csv")

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Convert categorical features
X = pd.get_dummies(X, drop_first=True)

# Encode target
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)

# Handle missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

print("Model Training Completed Successfully!")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
