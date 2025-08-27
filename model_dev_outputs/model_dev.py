# Loading the needed features for model development
import pandas as pd
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
import pickle
from data_prep import X_train_base, X_test_base, X_train_rfe, X_test_rfe, X_train_pca, X_test_pca, y_train, y_test

# Creating logistic Regression models
# base model
log_model_base = LogisticRegression(max_iter=1000, random_state=42)
log_model_base.fit(X_train_base, y_train)
y_pred_log_base=log_model_base.predict(X_test_base)
y_pred_proba_base = log_model_base.predict_proba(X_test_base)[:, 1]
# log rfe
log_model_rfe = LogisticRegression(max_iter=1000, random_state=42)
log_model_rfe.fit(X_train_rfe, y_train)
y_pred_log_rfe=log_model_rfe.predict(X_test_rfe)
y_pred_proba_rfe = log_model_rfe.predict_proba(X_test_rfe)[:, 1]
# log pca
log_model_pca = LogisticRegression(max_iter=1000, random_state=42)
log_model_pca.fit(X_train_pca, y_train)
y_pred_log_pca=log_model_pca.predict(X_test_pca)
y_pred_proba_pca = log_model_pca.predict_proba(X_test_pca)[:, 1]

# Creating XG_boost on base data and predictions
param_grid = {
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200, 300]
}

xgb_model = XGBClassifier()
grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_base, y_train)

xgb_model_base = grid_search.best_estimator_
# Generating predictions for the base xgboost model
y_pred_base = xgb_model_base.predict(X_test_base)

# Creating XG_boost on rfe data and predictions
param_grid = {
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200, 300]
}

xgb_model = XGBClassifier()
grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_rfe, y_train)

xgb_model_rfe = grid_search.best_estimator_
# Generating predictions for the rfe xgboost model
y_pred_rfe = xgb_model_rfe.predict(X_test_rfe)

# Creating XG_boost on pca data and predictions
param_grid = {
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200, 300]
}

xgb_model = XGBClassifier()
grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_pca, y_train)

xgb_model_pca = grid_search.best_estimator_
# Generating predictions for the pca xgboost model
y_pred_pca = xgb_model_pca.predict(X_test_pca)

# Storing models

xgb_model_base.save_model('xgboost_model_base.json')
xgb_model_rfe.save_model('xgboost_model_rfe.json')
xgb_model_pca.save_model('xgboost_model_pca.json')

with open('log_model_base.pkl', 'wb') as file:
    pickle.dump(log_model_base, file)
with open('log_model_rfe.pkl', 'wb') as file:
    pickle.dump(log_model_rfe, file)    
