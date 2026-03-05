import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_tweedie_deviance, r2_score

# =================================================================
# 1. DATA INGESTION & PATH VALIDATION
# =================================================================
file_path = os.path.join('data', 'insurance.csv')

if not os.path.exists(file_path):
    print(f"❌ ERROR: File not found at {file_path}")
    print("Ensure your folder structure is: Desktop/insurance/data/insurance.csv")
    exit()

df = pd.read_csv(file_path)
print(f"✅ Dataset Loaded Successfully. Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# =================================================================
# 2. EXPLORATORY DATA ANALYSIS (RESEARCH DOCUMENTATION)
# =================================================================
def perform_eda(data):
    print("\n--- [STATISTICAL SUMMARY] ---")
    print(data.describe().T)
    
    # Calculate Skewness (Critical for justifying Tweedie distribution)
    charge_skew = data['charges'].skew()
    print(f"\nTarget Variable Skewness: {charge_skew:.2f}")

    # Plot 1: Distribution of Charges
    plt.figure(figsize=(10, 5))
    sns.histplot(data['charges'], kde=True, color='royalblue', bins=40)
    plt.title("Figure 1: Distribution of Insurance Charges (Right-Skewed)", fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.show()

    # Plot 2: Non-Linear Interaction (BMI vs Charges by Smoking Status)
    plt.figure(figsize=(10, 5))
    sns.scatterplot(x='bmi', y='charges', hue='smoker', data=data, alpha=0.6)
    plt.title("Figure 2: BMI-Smoker Interaction (Pattern Discovery)", fontsize=14)
    plt.show()

perform_eda(df)

# =================================================================
# 3. RESEARCH-GRADE PREPROCESSING PIPELINE
# =================================================================
# Research models must separate features based on their statistical nature
cat_cols = ['sex', 'smoker', 'region']
num_cols = ['age', 'bmi', 'children']

# Pipeline: Scaler for numerical, One-Hot for categorical (dropping first to avoid collinearity)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first'), cat_cols)
    ])

# Split the data
X = df.drop('charges', axis=1)
y = df['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =================================================================
# 4. BASELINE: TWEEDIE GLM (ACTUARIAL GOLD STANDARD)
# =================================================================
# Note: power=1.5 represents a Compound Poisson-Gamma distribution.
# This is mathematically superior to Linear Regression for insurance data.
glm_tweedie = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', TweedieRegressor(power=1.5, link='log', alpha=0.5, max_iter=500))
])

glm_tweedie.fit(X_train, y_train)
y_pred = glm_tweedie.predict(X_test)

# =================================================================
# 5. RESEARCH EVALUATION METRICS
# =================================================================
mae = mean_absolute_error(y_test, y_pred)
deviance = mean_tweedie_deviance(y_test, y_pred, power=1.5)
r2 = r2_score(y_test, y_pred)

print("\n--- [RESEARCH STAGE 1: TWEEDIE GLM RESULTS] ---")
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"Mean Tweedie Deviance:     {deviance:.2f}")
print(f"R-Squared Score:           {r2:.4f}")

# Research Insight: Explain coefficients
feature_names = num_cols + list(glm_tweedie.named_steps['preprocessor']
                                .named_transformers_['cat']
                                .get_feature_names_out(cat_cols))
coeffs = glm_tweedie.named_steps['regressor'].coef_

print("\n--- [ACTUARIAL COEFFICIENTS (LOG-LINK)] ---")
for name, val in zip(feature_names, coeffs):
    print(f"{name:<20}: {val:.4f}")
from xgboost import XGBRegressor

# =================================================================
# 6. STAGE 2: MACHINE LEARNING ENHANCEMENT (BASE MARGIN METHOD)
# =================================================================

# Research Note: Because our GLM uses a 'log' link, we must pass 
# the predictions to XGBoost in log-space as a 'base_margin'.
y_train_pred_glm = glm_tweedie.predict(X_train)
y_test_pred_glm = glm_tweedie.predict(X_test)

log_margin_train = np.log(y_train_pred_glm)
log_margin_test = np.log(y_test_pred_glm)

# Prepare the data arrays
X_train_ml = glm_tweedie.named_steps['preprocessor'].transform(X_train)
X_test_ml = glm_tweedie.named_steps['preprocessor'].transform(X_test)

# Train the ML Enhancer
# Instead of residuals, we target the actual y_train, but starting from the GLM margin
ml_enhancer = XGBRegressor(
    objective='reg:tweedie', 
    tweedie_variance_power=1.5, 
    n_estimators=200, 
    learning_rate=0.03, 
    max_depth=4,
    random_state=42
)

# We fit using the actual target (y_train) but provide the GLM's 'starting point'
ml_enhancer.fit(X_train_ml, y_train, base_margin=log_margin_train)

# Generate Hybrid Predictions
# We pass the test margin to ensure the model continues from the GLM's test predictions
hybrid_preds = ml_enhancer.predict(X_test_ml, base_margin=log_margin_test)

# =================================================================
# 7. COMPARATIVE PERFORMANCE ANALYSIS
# =================================================================
# 'mae' and 'r2' are from the GLM block in Phase 1
hybrid_mae = mean_absolute_error(y_test, hybrid_preds)
hybrid_r2 = r2_score(y_test, hybrid_preds)
improvement = ((mae - hybrid_mae) / mae) * 100

print("\n" + "="*40)
print("FINAL RESEARCH COMPARISON (BASE MARGIN METHOD)")
print("="*40)
print(f"BASELINE GLM MAE:      ${mae:.2f}")
print(f"HYBRID MODEL MAE:      ${hybrid_mae:.2f}")
print(f"GLM R-SQUARED:         {r2:.4f}")
print(f"HYBRID R-SQUARED:      {hybrid_r2:.4f}")
print(f"ACCURACY IMPROVEMENT:  {improvement:.2f}%")
print("="*40)

# =================================================================
# 8. VISUAL VALIDATION
# =================================================================
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_test_pred_glm, alpha=0.4, label=f'GLM Baseline (R²={r2:.2f})', color='red')
plt.scatter(y_test, hybrid_preds, alpha=0.4, label=f'Hybrid Model (R²={hybrid_r2:.2f})', color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='Perfect Prediction')
plt.title("Research Results: GLM vs. Hybrid Performance", fontsize=14)
plt.xlabel("Actual Charges ($)")
plt.ylabel("Predicted Charges ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
import shap

# =================================================================
# 9. PHASE 3: RESEARCH INTERPRETABILITY (NATIVE SHAP)
# =================================================================
import xgboost as xgb

# To solve the compatibility error, we use the Native XGBoost SHAP interface
# We need to wrap our data in an XGBoost DMatrix
dtest = xgb.DMatrix(X_test_ml, base_margin=log_margin_test)

# Calculate SHAP values (contributions) directly from the booster
# pred_contribs=True returns the SHAP values
shap_contribs = ml_enhancer.get_booster().predict(dtest, pred_contribs=True)

# The last column in pred_contribs is the 'expected value' (the base rate)
# The other columns are the SHAP values for each feature
shap_values_array = shap_contribs[:, :-1]
expected_value = shap_contribs[0, -1]

print("\n✅ Native SHAP values calculated successfully.")

# Create the Research Plot: Global Feature Importance
# We use the mean absolute SHAP values to show which features 'fixed' the GLM most
shap_importance = np.abs(shap_values_array).mean(0)
importance_df = pd.DataFrame({'feature': feature_names, 'importance': shap_importance})
importance_df = importance_df.sort_values('importance', ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(importance_df['feature'], importance_df['importance'], color='teal')
plt.title("Figure 3: Global Feature Importance (ML Enhancer Contribution)", fontsize=14)
plt.xlabel("Mean |SHAP Value| (Average impact on premium adjustment)")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()

# =================================================================
# 10. PHASE 4: ETHICAL AUDIT (FAIRNESS ANALYSIS)
# =================================================================
def fairness_audit(y_true, y_hybrid, X_orig):
    # Calculate error for each row
    audit_df = X_orig.copy()
    audit_df['absolute_error'] = np.abs(y_true - y_hybrid)
    
    # Analyze by Sex (Standard Protected Attribute)
    sex_audit = audit_df.groupby('sex')['absolute_error'].mean()
    
    # Analyze by Region (Checking for geographic 'redlining')
    region_audit = audit_df.groupby('region')['absolute_error'].mean()
    
    print("\n" + "="*45)
    print("ETHICAL AUDIT: PREDICTION ERROR BIAS CHECK")
    print("="*45)
    print("Average MAE by Gender:")
    print(sex_audit.to_string())
    print("\nAverage MAE by Region:")
    print(region_audit.to_string())
    
    # Disparate Impact Ratio Calculation
    # We want to see if one group's error is significantly worse than another
    di_ratio = sex_audit.min() / sex_audit.max()
    print(f"\nGender Equality Metric (Error Ratio): {di_ratio:.4f}")
    
    # Scientific Threshold: > 0.80 (Standard for non-discrimination)
    if di_ratio > 0.8:
        print("RESULT: ✅ PASSED (Predictive fairness within 20% tolerance)")
    else:
        print("RESULT: ⚠️ FAIL (Potential bias detected in model accuracy)")
    print("="*45)

# Run the audit on the test set
X_test_orig = X.iloc[y_test.index]
fairness_audit(y_test, hybrid_preds, X_test_orig)