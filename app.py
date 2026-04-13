from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model & encoders
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
le_gender = pickle.load(open('le_gender.pkl', 'rb'))
le_edu = pickle.load(open('le_edu.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = int(request.form['age'])
        gender = request.form['gender']
        education = request.form['education']
        experience = float(request.form['experience'])

        # Handle unseen labels safely
        if gender not in le_gender.classes_:
            return render_template('index.html', prediction_text="Invalid Gender")

        if education not in le_edu.classes_:
            return render_template('index.html', prediction_text="Invalid Education Level")

        gender_encoded = le_gender.transform([gender])[0]
        edu_encoded = le_edu.transform([education])[0]

        features = np.array([[age, gender_encoded, edu_encoded, experience]])
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]

        return render_template(
            'index.html',
            prediction_text=f"Predicted Salary: ₹{int(prediction):,}"
        )

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)