"""Train the churn ensemble and promote it if it beats the current model.

Run `python src/train.py` by hand, or from cron / Task Scheduler for regular retraining.
"""
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score

from common import load_config, resolve
from features import AdvancedChurnFeatureEngineer
import warnings
warnings.filterwarnings('ignore')


def current_model_auc(path, X_test, y_test):
    """Score the model in use on the same test set, or return None if there is none."""
    if not path.is_file():
        return None
    return roc_auc_score(y_test, joblib.load(path).predict_proba(X_test)[:, 1])


def should_promote(new_auc, current_auc, min_gain=0.0):
    return current_auc is None or new_auc > current_auc + min_gain


def train_model():
    config = load_config()
    
    mlflow.set_experiment("Bank_Churn_Prediction")
    
    with mlflow.start_run() as run:
        print("1. Loading config and data...")
        df = pd.read_csv(resolve(config['data']['raw_path']))
        target_col = config['data']['target_col']
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found! Available columns are: {df.columns.tolist()}")

        cols_to_drop = config['data'].get('drop_cols', []) + [target_col]
        X = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
        y = df[target_col]

        print("2. Splitting data (Train/Test)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config['data']['test_size'], 
            random_state=config['data']['random_state'], stratify=y
        )

        mlflow.log_param("test_size", config['data']['test_size'])
        mlflow.log_param("random_state", config['data']['random_state'])
        mlflow.log_param("model_type", "VotingEnsemble_7_Models")

        print("3. Building Preprocessing Pipeline...")
        numeric_features = config['features']['numeric_features']
        categorical_features = config['features']['categorical_features']

        preprocessor = ColumnTransformer(transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
        ])

        print("4. Building the 7-model ensemble...")
        imbalance_weight = (y_train == 0).sum() / (y_train == 1).sum()
        
        xgb = XGBClassifier(random_state=42, eval_metric='auc', n_estimators=200, learning_rate=0.05, max_depth=3, colsample_bytree=0.8, subsample=0.8, scale_pos_weight=imbalance_weight)
        lgbm = LGBMClassifier(random_state=42, n_estimators=200, learning_rate=0.05, max_depth=5, class_weight='balanced', verbose=-1)
        cat = CatBoostClassifier(random_state=42, iterations=200, learning_rate=0.05, depth=5, auto_class_weights='Balanced', verbose=False)
        rf = RandomForestClassifier(random_state=42, n_estimators=200, max_depth=7, class_weight='balanced')
        et = ExtraTreesClassifier(random_state=42, n_estimators=200, max_depth=7, class_weight='balanced')
        ada = AdaBoostClassifier(random_state=42, n_estimators=100, learning_rate=0.1)
        lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)

        ensemble_model = VotingClassifier(
            estimators=[('xgb', xgb), ('lgbm', lgbm), ('cat', cat), ('rf', rf), ('et', et), ('ada', ada), ('lr', lr)],
            voting='soft'
        )

        model_pipeline = Pipeline(steps=[
            ('feature_engineer', AdvancedChurnFeatureEngineer()),
            ('preprocessor', preprocessor),
            ('classifier', ensemble_model)
        ])

        print("5. Training & Calibrating via Cross-Validation (This may take a minute)...")
        calibrated_model = CalibratedClassifierCV(model_pipeline, method='sigmoid', cv=5)
        calibrated_model.fit(X_train, y_train)

        print("6. Evaluating on Test Set...")
        final_probs = calibrated_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, final_probs)
        print(f"Final Test ROC AUC: {auc:.4f}")

        mlflow.log_metric("roc_auc", auc)

        # The pipeline holds XGBoost, LightGBM, CatBoost and a custom transformer,
        # which MLflow's default skops format rejects.
        mlflow.sklearn.log_model(
            calibrated_model,
            name="calibrated_ensemble_pipeline",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        print("7. Comparing with the current model...")
        save_path = resolve(config['model']['save_path'])
        current_auc = current_model_auc(save_path, X_test, y_test)
        promoted = should_promote(auc, current_auc, config['model']['min_auc_gain'])
        if current_auc is not None:
            print(f"Current model ROC AUC: {current_auc:.4f}")
            mlflow.log_metric("current_model_roc_auc", current_auc)
        mlflow.log_param("promoted", promoted)

        if promoted:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(calibrated_model, save_path)
            print(f"Promoted the new model to {save_path}")
        else:
            print("Kept the current model")
        print(f"MLflow run ID: {run.info.run_id}")


if __name__ == "__main__":
    train_model()