import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import pickle

data = {
    'study_hours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 10],
    'attendance': [60, 65, 70, 75, 80, 85, 90, 95, 50, 98],
    'previous_marks': [45, 50, 55, 60, 65, 70, 80, 85, 40, 95],
    'sleep_hours': [5, 6, 7, 7, 8, 8, 7, 8, 5, 9],
    'performance': [40, 45, 52, 60, 68, 75, 85, 90, 35, 98]
}

df = pd.DataFrame(data)

X = df.drop('performance', axis=1)
y = df['performance']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model Training Completed!")
print("Mean Absolute Error:",
      mean_absolute_error(y_test, predictions))

with open('student_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model Saved Successfully!")