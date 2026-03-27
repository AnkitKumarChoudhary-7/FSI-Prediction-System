from flask import Flask, request, render_template
import numpy as np
import pickle

application = Flask(__name__)
app = application

# Load model and scaler
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_data():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = int(request.form.get('Classes'))
        Region = int(request.form.get('Region'))

        features = [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]]

        scaled_data = standard_scaler.transform(features)
        prediction = ridge_model.predict(scaled_data)

        return render_template('index.html', results=round(prediction[0], 2))

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)