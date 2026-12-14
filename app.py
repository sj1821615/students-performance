from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Machine Learning Model
with open('student_model.pkl', 'rb') as file:
    model = pickle.load(file)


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
    if prediction >= 80:
        status = "Excellent"
    elif prediction >= 50:
        status = "Good"
    else:
        status = "Needs Improvement"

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
    return render_template('dashboard.html')
if __name__ == '__main__':
    app.run(debug=True)
    
