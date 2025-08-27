# Developing a Machine Learning Model to Predict Heart Disease and Interpret the Important Features for Detections

### Project Overview
Problem Statement: In the field of healthcare, continuous innovation has led to massive improvements in disease and health predictions versus traditional human diagnostics. Heart disease is one of the leading killers of both men and women in the United States. Many indicators related to personal attributes are believed to exists that could allow a predictive model to identify heart disease and allow for earlier intervention of treatments. Equally as needed as a reliable diagnosis is the ability to provide medical advice based on a deep understanding of the personal characteristcs that can indicate heart disease. This will allow for sound medical advice to avoid heart disease in the future for at-risk patients. 

Purpose Statement: The purpose of this research is to develop a highly accurate and explainable machine learning model for heart disease prediction. This research will explore a traditional statstical algorithm, logistic regression, which is known for being an excellent model choice for binary classification as needed in this instance. A more advanced XGBoost model will be implemented as well. These models will be trained and evaluated on three different feature sets. The first will be a baseline set of all the features. The second will be a reduced feature set using recursive feature elimination to find the top 10 features. The last will be a principal compoenent dataset of the top 8 componenets. This will help identify the important features related to heart disease prediction through analysis of model results and feature importance.

Research Questions:
1. Does RFE and PCA provide an improvement on model accuracy for heart disease?
2. Which features proide the highlest level of importance in modeling heart disease predictions?
3. Which combination of machine learning algorithm and feature reduction performs best on this dataset for predicting heart disease?


### Dataset Overview
 This dataset is composed of 14 attributes. Each potentially pertaining to heart disease. The num variable includes a severity of the heart disease where 0 is none and 1-3 are increasing in severity. The target is determined by 0 is no heart disease and 1 is some level of heart disease. This variable is added to the dataset from the num varibale

* id (Unique id for each patient)
* age (Age of the patient in years)
* origin (place of study)
* sex (Male/Female)
* cp chest pain type ([typical angina, atypical angina, non-anginal, asymptomatic])
* trestbps resting blood pressure (resting blood pressure (in mm Hg on admission to the hospital))
* chol (serum cholesterol in mg/dl)
* fbs (if fasting blood sugar > 120 mg/dl)
* restecg (resting electrocardiographic results) -- Values: [normal, stt abnormality, lv hypertrophy]
* thalach: maximum heart rate achieved
* exang: exercise-induced angina (True/ False)
* oldpeak: ST depression induced by exercise relative to rest
* slope: the slope of the peak exercise ST segment
* ca: number of major vessels (0-3) colored by fluoroscopy
* thal: [normal; fixed defect; reversible defect]
* num: severity of heart disesease 0- no disease, 1 -low, 2- moderate, 3- most extreme
* target added: 0 for no heart disease or 1 for heart disease

#### CRISP-DM Process
- Business Understanding: Devloped through an extensive literature review of other machine learning and feature extraction techniques to perform disease prediction

- Data Understanding: Completed in the data exploration and visualization notebook to understand which features most directly relate to the target varible

- Data Preparation: Handling of missing values, train-test-split (70-30), Recursive feature extraction to retain the top 10 features, principal component analysis to extract the top 8 components

- Modeling: XGBoost classification model used. For each training dataset (base, RFE, and PCA) a grid search is performed to find the optimal features for the model.

- Evaluation: Each model is assessed with a confusion matrix, accuracy, F1-score, precision, and recall to determine the best perfoming model

- Deployment: While the model is not deployed, the model structure is saved as part of the model_dev script for future use

### Repositiory Structure
* Data Folder: This folder contains the original raw data as well as the data splits for each feature engineering process
* data_exploartion_visualization folder: This folder contains the Data-Visualziation_and_understanding.ipynb. This notebook explores the raw data and visualizes the key features versus the target. It also contains a copy of the raw data and requirments.txt for ease of set-up and reading in the data
* model_dev_outputs: This folder contains the data_prep.py script which performs the data cleansing and feature engineering for model development. The model_dev.py builds the models and stores the models and test data outputs. The model_output_evaluation.ipynb will run the data preparation and model training as well as output the restuls for evaluation.
* In the main directory a copy of the requirements.txt is avaliable along with this ReadME.md


### How to Run the Project
1. Install the needed dependencies in the requirements.txt. This can be done with the Data-Visualization_and_understanding.ipynb. The first code cell is commented out. Remove this comment and run the code cell to install the dependencies.
2. Run the entire Data-Visualization_and_understanding.ipynb to view the data characteristics and visualizations of feature relationships to the the target variable.
3. Run the model_output_evaluation.ipynb to view the results of the various models developed. The first code cell will run data_prep.py to prepare the data and store the splits for each model training and feature engineering process. It will also run model_dev.py which will train each model and store the testing outputs as well as the models for future deployment. This first cell will take a few minutes to run.
4. Examine the remaining outputs of model_output_evaluation.ipynb to view the results of each model. 

### Dependencies
Included in the requirements.txt. These can be installed by uncommenting and running the first code block of Data-Visualization_and_understanding.ipynb

* pandas==2.0.2
* seaborn==0.12.2
* matplotlib==3.7.2
* sklearn==1.3.0
* xgboost==2.0.3


#### Results and Insights

# Insights from EDA:
* Men are much more likely to have the heart disease
* exercise induced anigina =True is much more likely to have heart disease
* Thal normal is much less likely to have heart disease
* Higher ages are more likely to have heart disease
* High thalch is less likely to have heart disease



#### Results:
 1. PCA produces a slightly better result versusw the base and RFE models (80% versus 79% and 78%)
 2. RFE produces nearly identifcal results to the full dataset for the XGBoost model. PCA does not improve results
 3. Sex, angina, and age have the largest absolute values of the coefficients for the logistic regression models showing the greatest importance for these models
 4. Chol, sex, angina, and oldpeak are high important features in the XGBoost models
 5. The most accurate and best performing model is the XGBoost model using RFE

* XGB RFE Accuracy: 0.8188405797101449
* XGB RFE F1-Score: 0.8376623376623378
* XGB RFE Precision: 0.8486842105263158
* XGB RFE Recall: 0.8269230769230769
