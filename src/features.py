import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class AdvancedChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): 
        return self
        
    def transform(self, X):
        X_new = X.copy()
        
        # Adding some safety checks for Production
        if 'Balance' in X_new.columns and 'EstimatedSalary' in X_new.columns:
            X_new['Balance_to_Salary_Ratio'] = X_new['Balance'] / (X_new['EstimatedSalary'] + 1e-6)
        if 'Tenure' in X_new.columns and 'Age' in X_new.columns:
            X_new['Tenure_to_Age_Ratio'] = X_new['Tenure'] / X_new['Age']
        if 'IsActiveMember' in X_new.columns and 'HasCrCard' in X_new.columns:
            X_new['Active_Credit_Card'] = X_new['IsActiveMember'] * X_new['HasCrCard']
        if 'Balance' in X_new.columns and 'NumOfProducts' in X_new.columns:
            X_new['Balance_per_Product'] = X_new['Balance'] / (X_new['NumOfProducts'] + 1)
        if 'Age' in X_new.columns:
            X_new['Is_Elderly'] = (X_new['Age'] > 50).astype(int)
            
        return X_new