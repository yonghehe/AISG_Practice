#!/usr/bin/env python
# coding: utf-8

# # EDA

# In[29]:


import pandas as pd

df = pd.read_csv('./data/regression_bonus_practice_data.csv')
df.head()


# In[30]:


df['final_test'].isnull().head()


# In[31]:


df.info()


# In[32]:


df.describe()


# In[33]:


df.isnull().sum()


# In[34]:


int(df.duplicated().sum())


# # Data Preparation

# ## Data Cleaning

# ### Filling empty cells

# In[35]:


# CCA is a categorical column so we take null CCA as not having any CCA
df['CCA'] = df['CCA'].fillna(value="None")
# Since final_test is the label, we need to drop rows with missing labels
df.dropna(subset=['final_test'], inplace=True)
# Attendance has missing numerical values so the mean value is used for fillna
df['attendance_rate'] = df['attendance_rate'].fillna(df['attendance_rate'].mean(numeric_only=True))
# Check 
df.isnull().sum()


# ### Checking for mislabelled data within categorical columns

# In[36]:


import math
import matplotlib.pyplot as plt
import seaborn as sns


# In[37]:


sns.set_style("whitegrid")

MAX_CATEGORIES = 20   # skip / trim columns with more unique values than this

cat_cols = df.columns.tolist()

# Drop columns that are too high-cardinality to be useful as bar charts
cat_cols = [c for c in cat_cols if df[c].nunique() <= MAX_CATEGORIES]

print(f"Plotting {len(cat_cols)} columns: {cat_cols}")

BATCH_SIZE = 4          # 2 per row x 2 rows per figure
n_per_row = 2

for start in range(0, len(cat_cols), BATCH_SIZE):
    batch = cat_cols[start:start + BATCH_SIZE]
    n_rows = math.ceil(len(batch) / n_per_row)

    fig, axes = plt.subplots(n_rows, n_per_row, figsize=(14, 5 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(batch):
        ax = axes[i]
        order = df[col].value_counts().index          # sorted by frequency
        sns.countplot(x=col, data=df, ax=ax, order=order)
        ax.set_title(f'{col}  (n={df[col].nunique()} unique)', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        for p in ax.patches:
            h = p.get_height()
            if h > 0:
                ax.annotate(f'{int(h)}',
                            (p.get_x() + p.get_width()/2., h),
                            ha='center', va='bottom', fontsize=8)

    for j in range(len(batch), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.show()
    plt.close(fig)      # <- frees memory, prevents accumulation


# **From the bar chart output, there are several columns with mislabelled data. In the tuition column there are entries with "Y" and "N" that should be labelled "Yes" and "No". In the age column there are 5 entries with negative values**
# **that should be removed and students with ages 5 and 6 that should not be taking O levels. In the CCA column there are entries with fully capitalised names of the CCA labels they represent.**

# ### Standardising Categorical Labels

# In[38]:


# Replace "Y" and "N" to "Yes" and "No" in 'tuition' column
df ['tuition'] = df['tuition'].replace('Y', 'Yes')
df ['tuition'] = df['tuition'].replace('N', 'No')

# Assuming the ages 5 and 6 were meant to be data collected as ages 15 and 16 (Appropriate age for taking O levels), ages 5 and 6 will be replaced with 15 and 16 respectively. Assuming -5 was an supposed to represent 15, it is also replaced with 15. 
# However the single entry with age -4 is regarded as an outlier and can be removed without significant impact on the data
df['age'] = df['age'].replace(5, 15)
df['age'] = df['age'].replace(6, 16)
df['age'] = df['age'].replace(-5, 15)
df= df[df['age'] != -4]

# Replace labels in column CCA with fully uncapitalised letters to avoid misclassification
df['CCA'] = df['CCA'].str.lower()


# ### Feature Engineering

# **Combining sleep_time and wake_time features into a singular feature "sleeping_hours" which is more representative of how the class label might be influenced**

# In[39]:


import numpy as np
# 1. Clean the time strings by adding seconds ':00' so pandas reads them as HH:MM:SS
wake = pd.to_timedelta(df['wake_time'] + ':00')
sleep = pd.to_timedelta(df['sleep_time'] + ':00')

# 2. Subtract wake time from sleep time (wake_time - sleep_time)
delta = wake - sleep

# 3. Handle the midnight wrap-around (e.g., sleeping at 22:00, waking at 6:00)
delta = np.where(delta < pd.Timedelta(0), delta + pd.Timedelta(days=1), delta)

# 4. Overwrite the column with the correct fractional hours
df['sleeping_hours'] = delta.astype(int) / 3600000000


print(df.tail())


# In[40]:


# Now that sleeping_hours is engineered as a feature drawing data from sleep_time and wake_time, these 2 features can be removed from the dataset
# Index, student_id are irrelevant features that do not contribute meaningful information to the dataset and can be dropped as well
df = df.drop(columns=['sleep_time', 'wake_time', 'index', 'student_id', 'bag_color'])

# bag_color was decided to be dropped as a feature as it is logically unlikely to impact a student's grade. Including it in the training data would increase dimensionality unecessarily and may lead to overfitting.
#df.drop(columns=['bag_color'])


# ### Data Splitting

# In[41]:


# Separate the data into features and target
X = df.drop(columns='final_test')
y = df['final_test']


# In[42]:


from sklearn.model_selection import train_test_split


# Split the data into training (80%) and test-validation (20%) sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=2313)

# Split the test-validation set (20%) into validation (10%) and test (10%) sets
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=2313)


# In[43]:


# Display the shapes of the splits to verify
print("Training set shape:", X_train.shape, y_train.shape)
print("Validation set shape:", X_val.shape, y_val.shape)
print("Test set shape:", X_test.shape, y_test.shape)


# ### Feature Scaling

# In[44]:


X.select_dtypes(include='number').std()


# In[45]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Define numerical features to be standardized
numerical_features = ['number_of_siblings', 'n_male', 'n_female', 'age', 'hours_per_week','attendance_rate' ,'sleeping_hours']

# Create a numerical transformer pipeline
numerical_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])


# Looking at the ranges & standard deviations of our numerical values, there is no large difference in the magnitudes or ranges of any variable. Feature scaling is not necessary in this case

# ### Feature Encoding

# In[46]:


from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Define nomial features to be one-hot encoded
nominal_features = ['direct_admission',	'CCA',	'learning_style',	'gender',	'tuition', 'mode_of_transport'	]


# Create a nominal transformer pipeline
nominal_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore',drop='if_binary')) #reduces extra columns created from one hot encoder for binary variables
])



# #### Combined Pipeline

# In[47]:


from sklearn.compose import ColumnTransformer

# Combine transformers into a single ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('nom', nominal_transformer, nominal_features),
        #('ord', ordinal_transformer, ordinal_features),
        #('pass', 'passthrough', passthrough_features) # Pass through the storey_range feature without transformation
    ],
    remainder='passthrough',
    n_jobs=-1
    )


# In[48]:


preprocessor


# ## Model Development

# ### linear regression

# In[49]:


from sklearn.linear_model import LinearRegression

# Create the pipeline with a linear regression model
lr_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])


# In[50]:


lr_pipeline


# In[51]:


# Fit the pipeline to the training data
lr_pipeline.fit(X_train, y_train)

# Predict on the validation set
y_val_pred = lr_pipeline.predict(X_val)


# In[52]:


y_val_pred


# ### Model Evaluation

# In[53]:


from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

# Calculate regression metrics for validation set
val_mae = mean_absolute_error(y_val, y_val_pred)
val_mse = mean_squared_error(y_val, y_val_pred)
val_rmse = root_mean_squared_error(y_val, y_val_pred)  # RMSE is the square root of MSE
val_r2 = r2_score(y_val, y_val_pred)

# Display the metrics
print(f"Validation MAE: {val_mae}")
print(f"Validation MSE: {val_mse}")
print(f"Validation RMSE: {val_rmse}")
print(f"Validation R2: {val_r2}")


# ### Ridge Regression

# In[54]:


from sklearn.linear_model import Ridge

# Fit Ridge Regression with lambda (alpha in scikit-learn)
ridge_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge(alpha=1))
])
ridge_pipeline.fit(X_train, y_train)

# Predict on the validation set with Ridge Regression
y_val_pred_ridge = ridge_pipeline.predict(X_val)

# Calculate regression metrics for validation set with Ridge Regression
val_mae_ridge = mean_absolute_error(y_val, y_val_pred_ridge)
val_mse_ridge = mean_squared_error(y_val, y_val_pred_ridge)
val_rmse_ridge = root_mean_squared_error(y_val, y_val_pred_ridge)  # RMSE is the square root of MSE
val_r2_ridge = r2_score(y_val, y_val_pred_ridge)

# Display the metrics for Ridge Regression
print("Ridge Regression Metrics:")
print(f"Ridge Validation MAE: {val_mae_ridge}")
print(f"Ridge Validation MSE: {val_mse_ridge}")
print(f"Ridge Validation RMSE: {val_rmse_ridge}")
print(f"Ridge Validation R²: {val_r2_ridge}")


# ### Lasso Regression

# In[55]:


from sklearn.linear_model import Lasso

# Fit Lasso Regression with default alpha
lasso_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Lasso(alpha=1))
])
lasso_pipeline.fit(X_train, y_train)

# Predict on the validation set with Lasso Regression
y_val_pred_lasso = lasso_pipeline.predict(X_val)

# Calculate regression metrics for validation set with Lasso Regression
val_mae_lasso = mean_absolute_error(y_val, y_val_pred_lasso)
val_mse_lasso = mean_squared_error(y_val, y_val_pred_lasso)
val_rmse_lasso = root_mean_squared_error(y_val, y_val_pred_lasso)  # RMSE is the square root of MSE
val_r2_lasso = r2_score(y_val, y_val_pred_lasso)

# Display the metrics for Lasso Regression
print("Lasso Regression Metrics:")
print(f"Lasso Validation MAE: {val_mae_lasso}")
print(f"Lasso Validation MSE: {val_mse_lasso}")
print(f"Lasso Validation RMSE: {val_rmse_lasso}")
print(f"Lasso Validation R²: {val_r2_lasso}")


# In[56]:


# Extract the coefficients of the linear and lasso regression models
lr_coefs = lr_pipeline.named_steps['regressor'].coef_
lasso_coefs = lasso_pipeline.named_steps['regressor'].coef_

# Extract feature names after preprocessing
feature_names = (
    numerical_features +
    list(preprocessor.transformers_[1][1].named_steps['onehot'].get_feature_names_out(nominal_features)) 

)

# Create a DataFrame for plotting
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Linear Regression': lr_coefs,
    'Lasso Regression': lasso_coefs
})

# Melt the DataFrame to long format for seaborn
coef_df = coef_df.melt(id_vars='Feature', var_name='Model', value_name='Coefficient')

# Plotting the coefficients with seaborn
plt.figure(figsize=(14, 8))
sns.barplot(data=coef_df, x='Feature', y='Coefficient', hue='Model', palette=['darkblue', 'salmon'])

plt.xlabel('Feature')
plt.ylabel('Coefficient Magnitude')
plt.title('Bar Plot of Linear Regression and Lasso Regression Coefficients')
plt.xticks(rotation=90)
plt.grid(True, axis='y')
plt.legend(loc='upper left')
plt.show()


# ## Hyperparameter Tuning

# ### GridSearchCV

# In[57]:


from sklearn.model_selection import GridSearchCV

param_grid = {
    'regressor__alpha': [0.1, 1, 10, 100, 1000],
    'regressor__fit_intercept': [True, False]
}

# Create the pipeline with a ridge regression model
ridge_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge())
])

# Create the pipeline with a lasso regression model
lasso_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Lasso())
])

# Perform grid search with cross-validation for Ridge regression
ridge_grid_search = GridSearchCV(ridge_pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
ridge_grid_search.fit(X_train, y_train)

# Perform grid search with cross-validation for Lasso regression
lasso_grid_search = GridSearchCV(lasso_pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
lasso_grid_search.fit(X_train, y_train)


# ### Random Search CV

# In[58]:


from sklearn.model_selection import RandomizedSearchCV

# Define the parameter distributions for hyperparameter tuning
param_grid = {
    'regressor__alpha': [0.1, 1, 10, 100, 1000],
    'regressor__fit_intercept': [True, False]
}

# Create the pipeline with a ridge regression model
ridge_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge())
])

# Create the pipeline with a lasso regression model
lasso_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Lasso())
])

# Perform randomized search with cross-validation for Ridge regression
ridge_random_search = RandomizedSearchCV(ridge_pipeline, param_distributions=param_grid, n_iter=10, cv=5, scoring='r2', random_state=42, n_jobs=-1)
ridge_random_search.fit(X_train, y_train)

# Perform randomized search with cross-validation for Lasso regression
lasso_random_search = RandomizedSearchCV(lasso_pipeline, param_distributions=param_grid, n_iter=10, cv=5, scoring='r2', random_state=42, n_jobs=-1)
lasso_random_search.fit(X_train, y_train)


# In[59]:


# Print the best parameters found by random search for Ridge regression
print("Best Ridge parameters:", ridge_random_search.best_params_)

# Print the best parameters found by random search for Lasso regression
print("Best Lasso parameters:", lasso_random_search.best_params_)


# **Final Eval**

# In[60]:


# Best model from Ridge regression (Grid Search)
best_ridge_model = ridge_grid_search.best_estimator_

# Predict on the test set with Ridge Regression
y_test_pred_ridge = best_ridge_model.predict(X_test)

# Calculate regression metrics for the test set for Ridge
test_mae_ridge = mean_absolute_error(y_test, y_test_pred_ridge)
test_mse_ridge = mean_squared_error(y_test, y_test_pred_ridge)
test_rmse_ridge = root_mean_squared_error(y_test, y_test_pred_ridge)
test_r2_ridge = r2_score(y_test, y_test_pred_ridge)

print("Best Ridge Regression Model, Final Test Metrics:")
print(f"Final Test MAE: {test_mae_ridge}")
print(f"Final Test MSE: {test_mse_ridge}")
print(f"Final Test RMSE: {test_rmse_ridge}")
print(f"Final Test R²: {test_r2_ridge}")


# 

# ## KNN evaluation

# In[70]:


from sklearn.neighbors import KNeighborsRegressor
from sklearn.datasets import make_regression

knn_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', KNeighborsRegressor(n_neighbors=5, p=3))
])

knn_pipeline


# In[71]:


# Fit the pipeline to the training data
knn_pipeline.fit(X_train, y_train)

# Predict on the validation set
y_val_pred_knn = knn_pipeline.predict(X_val)


# In[72]:


from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

# Calculate regression metrics for validation set
val_mae = mean_absolute_error(y_val, y_val_pred_knn)
val_mse = mean_squared_error(y_val, y_val_pred_knn)
val_rmse = root_mean_squared_error(y_val, y_val_pred_knn)  # RMSE is the square root of MSE

# Display the metrics
print(f"Validation MAE: {val_mae}")
print(f"Validation MSE: {val_mse}")
print(f"Validation RMSE: {val_rmse}")


# In[79]:


from sklearn.model_selection import GridSearchCV
param_grid = {
    'regressor__n_neighbors': [2,3,4,5,6,7,8,9,10],
    'regressor__p': [1,2,3,4]
}

knn_optimal_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor',KNeighborsRegressor())
])

knn_grid_search = GridSearchCV(knn_optimal_pipeline,param_grid,cv=5, scoring='neg_mean_squared_error',n_jobs=-1)
knn_grid_search.fit(X_train, y_train)


# In[80]:


print("best_knn_params:", knn_grid_search.best_params_)


# In[81]:


# Best model from knn regression (Grid Search)
best_knn_model = knn_grid_search.best_estimator_

# Predict on the test set with knn
y_test_pred_knn = best_knn_model.predict(X_test)

# Calculate regression metrics for the test set for knn
test_mae_knn = mean_absolute_error(y_test, y_test_pred_knn)
test_mse_knn = mean_squared_error(y_test, y_test_pred_knn)
test_rmse_knn = root_mean_squared_error(y_test, y_test_pred_knn)
test_r2_knn = r2_score(y_test, y_test_pred_knn)

print("Best KNN Model, Final Test Metrics:")
print(f"Final Test MAE: {test_mae_knn}")
print(f"Final Test MSE: {test_mse_knn}")
print(f"Final Test RMSE: {test_rmse_knn}")
print(f"Final Test R²: {test_r2_knn}")

