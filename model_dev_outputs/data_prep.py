# Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np

# Loading the data
data=pd.read_csv('heart_disease_uci.csv')

# Filling missing numeric columns with median
data['trestbps'].fillna(data['trestbps'].median(), inplace=True)
data['chol'].fillna(data['chol'].median(), inplace=True)
data['thalch'].fillna(data['thalch'].median(), inplace=True)
data['oldpeak'].fillna(data['oldpeak'].median(), inplace=True)

#Dropping ca due to large count of missing vales
data.drop(columns=['ca'],inplace=True)


# Filling missing categorical variables with mode
data['fbs'].fillna(data['fbs'].mode()[0], inplace=True)
data['restecg'].fillna(data['restecg'].mode()[0], inplace=True)
data['exang'].fillna(data['exang'].mode()[0], inplace=True)
data['slope'].fillna(data['slope'].mode()[0], inplace=True)

#Dropping thal due to large count of missing vales
data.drop(columns=['thal'],inplace=True)

# Creating the heart disease target
data['target']=data['num'].map(lambda x: 1 if x>0 else 0)

# Creating inputs and target
X=data.drop(columns=['id','dataset','num'])
y=data['target']

# Creating feature set
cat_data=X[['sex','cp','fbs','restecg','exang','slope']]
num_data=X[['age','trestbps','chol','thalch','oldpeak']]

cat_data=pd.get_dummies(cat_data,drop_first=True,dtype=int)
X_feat=pd.concat([num_data,cat_data],axis=1)

# Creating a baseline train/test split 70/30
X_train_base, X_test_base, y_train, y_test = train_test_split(X_feat, y, test_size=0.3, random_state=42)

# Recursive Feature Engineering for XGBoost Model
# Selecting the top 10 features

# Define the model
model = XGBClassifier()

# Initialize RFE with the model and desired number of features
rfe = RFE(estimator=model, n_features_to_select=10)

# Fit RFE to the data
rfe.fit(X_feat, y)

# Get selected features
selected_features = list(X_feat.columns[rfe.get_support()])
X_train_rfe=X_train_base[selected_features]
X_test_rfe=X_test_base[selected_features]

# PCA datasets
# Scaling data for PCA
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_base)
X_test_scaled=scaler.transform(X_test_base)

# Retain 8 principal components
pca = PCA(n_components=8) 

# Fit PCA to the scaled data and transform it
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled) 

X_train_base.to_csv('training_features_base.csv')
X_test_base.to_csv('testing_features_base.csv')
X_train_rfe.to_csv('training_features_rfe.csv')
X_test_rfe.to_csv('testing_features_rfe.csv')

np.save('X_train_pca.npy',X_train_pca)
np.save('X_test_pca.npy',X_test_pca)
