import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

data = pd.read_csv("ML/ML_project1/student_scores.csv")
x = data[['Hours']]
y = data['Score']

model = LinearRegression()
model.fit(x,y)

predicted_score = model.predict(x)

mae = mean_absolute_error(y , predicted_score)
mse = mean_squared_error(y,predicted_score)
rmse = np.sqrt(mse)

print("MAE: ",mae)
print("MSE: ", mse)
print("RMSE: ", rmse)

new_hours = float(input("Entre how much hours you studies"))
new_predict = model.predict([[new_hours]])
print(f"prediction for {new_hours} is score ={new_predict}")