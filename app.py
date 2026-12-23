from flask import Flask, render_template, request
import os
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

STUDENT_COLUMNS = [
    'study_hours',
    'attendance',
    'sleep_hours',
    'previous_marks',
    'predicted_marks',
    'category'
]
STUDENTS_PATH = os.path.join(app.root_path, 'students.csv')

# Load Machine Learning Model
with open('student_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Start each app process with an empty prediction history.
pd.DataFrame(columns=STUDENT_COLUMNS).to_csv(STUDENTS_PATH, index=False)


# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Page
@app.route('/predict', methods=['POST'])
def predict():

    name = request.form['name']
    study_hours = float(request.form['study_hours'])
    attendance = float(request.form['attendance'])
    previous_marks = float(request.form['previous_marks'])
    sleep_hours = float(request.form['sleep_hours'])

    # Student Data
    features = np.array([[
        study_hours,
        attendance,
        previous_marks,
        sleep_hours
    ]])

    # Prediction
    prediction = model.predict(features)[0]
    prediction = round(float(prediction), 2)

    # Performance Status
    if prediction > 85:
        status = "Excellent"
    elif prediction >= 60:
        status = "Good"
    else:
        status = "Needs Improvement"

    student = pd.DataFrame([{
        'study_hours': study_hours,
        'attendance': attendance,
        'sleep_hours': sleep_hours,
        'previous_marks': previous_marks,
        'predicted_marks': prediction,
        'category': status
    }], columns=STUDENT_COLUMNS)
    student.to_csv(
        STUDENTS_PATH,
        mode='a',
        header=not os.path.exists(STUDENTS_PATH) or os.path.getsize(STUDENTS_PATH) == 0,
        index=False
    )

    # Show Result
    return render_template(
        'result.html',
        name=name,
        prediction=prediction,
        status=status
    )
@app.route('/graph')
def graph():
    return render_template('graph.html')
@app.route('/about')
def about():
    return render_template('about.html')
@app.route('/dashboard')
def dashboard():
    if os.path.exists(STUDENTS_PATH) and os.path.getsize(STUDENTS_PATH) > 0:
        try:
            students = pd.read_csv(STUDENTS_PATH)
        except pd.errors.EmptyDataError:
            students = pd.DataFrame(columns=STUDENT_COLUMNS)
    else:
        students = pd.DataFrame(columns=STUDENT_COLUMNS)

    predicted_marks = pd.to_numeric(
        students.get('predicted_marks', pd.Series(dtype=float)),
        errors='coerce'
    )
    study_hours = pd.to_numeric(
        students.get('study_hours', pd.Series(dtype=float)),
        errors='coerce'
    )
    attendance = pd.to_numeric(
        students.get('attendance', pd.Series(dtype=float)),
        errors='coerce'
    )
    previous_marks = pd.to_numeric(
        students.get('previous_marks', pd.Series(dtype=float)),
        errors='coerce'
    )

    excellent = int((predicted_marks > 85).sum())
    good = int(((predicted_marks >= 60) & (predicted_marks <= 85)).sum())
    needs_improvement = int((predicted_marks < 60).sum())

    def average(values):
        return round(float(values.mean()), 2) if values.notna().any() else 0

    study_marks = [
        {'x': float(hours), 'y': float(mark)}
        for hours, mark in zip(study_hours, predicted_marks)
        if pd.notna(hours) and pd.notna(mark)
    ]
    attendance_marks = [
        {'x': float(value), 'y': float(mark)}
        for value, mark in zip(attendance, predicted_marks)
        if pd.notna(value) and pd.notna(mark)
    ]

    return render_template(
        'dashboard.html',
        total_students=len(students),
        excellent=excellent,
        good=good,
        needs_improvement=needs_improvement,
        average_marks=average(predicted_marks),
        average_study_hours=average(study_hours),
        average_attendance=average(attendance),
        performance_distribution=[excellent, good, needs_improvement],
        study_marks=study_marks,
        attendance_marks=attendance_marks,
        marks_comparison=[
            average(previous_marks),
            average(predicted_marks)
        ]
    )
if __name__ == '__main__':
    app.run(debug=True)
    
