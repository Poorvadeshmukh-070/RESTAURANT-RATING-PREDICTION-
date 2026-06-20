# =====================================================================
# RESTAURANT RATING PREDICTION WITH ATTRACTIVE VISUALIZATIONS
# =====================================================================

# Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# =====================================================================
# LOAD DATASET
# =====================================================================

df = pd.read_csv("Dataset .csv")

print("=" * 60)
print("RESTAURANT RATING PREDICTION")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# =====================================================================
# DATA PREPROCESSING
# =====================================================================

# Remove unnecessary columns if present
columns_to_drop = ['Restaurant ID', 'Restaurant Name']

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# Target Variable
target = 'Aggregate rating'

# Handle Missing Values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    elif pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mean())

# Encode Categorical Variables
label_encoders = {}

for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

# =====================================================================
# FEATURES & TARGET
# =====================================================================

X = df.drop(columns=[target])
y = df[target]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================================
# MODEL TRAINING
# =====================================================================

model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# =====================================================================
# MODEL EVALUATION
# =====================================================================

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nMean Squared Error : {mse:.4f}")
print(f"R² Score           : {r2:.4f}")

# =====================================================================
# FEATURE IMPORTANCE
# =====================================================================

importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

importance['Abs_Coefficient'] = importance['Coefficient'].abs()

importance = importance.sort_values(
    by='Abs_Coefficient',
    ascending=False
)

print("\nTop 10 Influential Features:")
print(importance[['Feature', 'Coefficient']].head(10))

# =====================================================================
# VISUALIZATION 1 - MULTICOLOR FEATURE IMPORTANCE BAR CHART
# =====================================================================

top_features = importance.head(10)

plt.figure(figsize=(12, 7))

colors = plt.cm.rainbow(np.linspace(0, 1, len(top_features)))

bars = plt.barh(
    top_features['Feature'],
    top_features['Coefficient'],
    color=colors,
    edgecolor='black'
)

plt.xlabel("Coefficient Value", fontsize=12, fontweight='bold')
plt.ylabel("Features", fontsize=12, fontweight='bold')
plt.title(
    "Top 10 Influential Features",
    fontsize=18,
    fontweight='bold'
)

plt.gca().invert_yaxis()

plt.grid(
    axis='x',
    linestyle='--',
    alpha=0.4
)

# Add coefficient values on bars
for bar in bars:
    width = bar.get_width()

    plt.text(
        width,
        bar.get_y() + bar.get_height()/2,
        f'{width:.2f}',
        va='center',
        fontsize=9
    )

plt.tight_layout()
plt.show()

# =====================================================================
# VISUALIZATION 2 - ATTRACTIVE PIE CHART
# =====================================================================

rating_labels = [
    'Poor (0-1)',
    'Average (1-2.5)',
    'Good (2.5-4)',
    'Excellent (4-5)'
]

rating_bins = [-1, 1, 2.5, 4, 5]

df_ratings = pd.cut(
    df[target],
    bins=rating_bins,
    labels=rating_labels
)

rating_counts = df_ratings.value_counts()

plt.figure(figsize=(9, 9))

colors = [
    '#FF4B5C',
    '#FFA41B',
    '#2ECC71',
    '#3498DB'
]

explode = (0.05, 0.05, 0.05, 0.10)

plt.pie(
    rating_counts,
    labels=rating_counts.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=colors,
    explode=explode,
    shadow=True,
    wedgeprops={
        'edgecolor': 'white',
        'linewidth': 2
    },
    textprops={
        'fontsize': 12,
        'fontweight': 'bold'
    }
)

plt.title(
    "Distribution of Restaurant Ratings",
    fontsize=18,
    fontweight='bold',
    pad=20
)

plt.tight_layout()
plt.show()

# =====================================================================
# VISUALIZATION 3 - ACTUAL VS PREDICTED SCATTER PLOT
# =====================================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    y_pred,
    c=np.arange(len(y_test)),
    cmap='rainbow',
    alpha=0.7,
    edgecolors='black'
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    linewidth=2
)

plt.xlabel("Actual Ratings", fontsize=12, fontweight='bold')
plt.ylabel("Predicted Ratings", fontsize=12, fontweight='bold')
plt.title(
    "Actual vs Predicted Ratings",
    fontsize=18,
    fontweight='bold'
)

plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# =====================================================================
# FINAL SUMMARY
# =====================================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"Model Accuracy (R² Score): {r2:.2%}")
print(f"Mean Squared Error: {mse:.4f}")
print("=" * 60)