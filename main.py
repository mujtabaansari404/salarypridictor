import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

try:
    data = pd.read_csv("data\Salary_dataset.csv")
    copy = data.copy()
    print(copy.head())
    print("data successfully loaded ✅")
except FileNotFoundError:
    print("data not exist")

X = copy[['YearsExperience']]  
y = copy['Salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("data splited✅")

Model = LinearRegression()
Model.fit(X_train, y_train)
print("model trained✅")

y_pred = Model.predict(X_test)

plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', label='Predicted')
plt.xlabel('YearsExperience')
plt.ylabel('Salary')
plt.legend()
plt.show()

new_exp = [[6.5]]
pred_salary = Model.predict(new_exp)
print(f"Predicted Salary for 6.5 years experience: {pred_salary[0]:.2f}")

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")


