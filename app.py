from flask import Flask, render_template, request
import pickle
import numpy as np

# Load model
filename = 'diabetes-prediction-rfc-model.pkl'
classifier = pickle.load(open(filename, 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', error=None)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data and convert to appropriate types
            preg = int(request.form['pregnancies'])
            glucose = int(request.form['glucose'])
            bp = int(request.form['bloodpressure'])
            st = int(request.form['skinthickness'])
            insulin = int(request.form['insulin'])
            bmi = float(request.form['bmi'])
            dpf = float(request.form['dpf'])
            age = int(request.form['age'])
        except ValueError:
            # Return error if input is invalid
            return render_template('index.html', error="Please enter valid numeric values for all fields.")

        # Prepare data for prediction
        data = np.array([[preg, glucose, bp, st, insulin, bmi, dpf, age]])
        prediction = classifier.predict(data)[0]

        # Determine Stage
        # Adjust thresholds for prediabetic if needed
        if prediction == 0:
            if glucose >= 140:  # Example: prediabetic threshold
                stage = "Level-1"  # Prediabetic
            else:
                stage = "Level-0"  # Normal
        else:
            stage = "Level-2"     # Diabetic

        return render_template('result.html', prediction=prediction, stage=stage)

if __name__ == '__main__':
    app.run(debug=True)
