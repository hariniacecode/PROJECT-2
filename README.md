This project uses the load_diabetes dataset from scikit‑learn to build a machine learning model that predicts diabetes progression. The dataset contains numerical medical features such as age, BMI, blood pressure, and serum measurements.

A Decision Tree Regressor was chosen for this project because it:
- handles non‑linear relationships naturally
- does not require feature scaling
- is easy to interpret
- automatically captures interactions between features
Decision trees split the data based on threshold values of individual features, so preprocessing steps like normalization or standardization were not necessary.

 Workflow Overview
- Loaded the dataset using sklearn.datasets.load_diabetes
- Split the data into training and testing sets
- Trained a Decision Tree Regressor on the training data
- Evaluated the model using metrics such as R² score and mean squared error
