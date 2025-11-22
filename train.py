import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_scaled, y_train)

# Save
joblib.dump(model, "models/iris_model.pkl")
joblib.dump(scaler, "models/iris_scaler.pkl")

print("Model + Scaler saved successfully!")
