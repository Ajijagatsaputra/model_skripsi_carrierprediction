from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load("data_model.pkl")

job_titles = {
    0: 'AI ML Specialist',
    1: 'API Specialist',
    2: 'Application Support Engineer',
    3: 'Business Analyst',
    4: 'Customer Service Executive',
    5: 'Cyber Security Specialist',
    6: 'Database Administrator',
    7: 'Graphics Designer',
    8: 'Hardware Engineer',
    9: 'Helpdesk Engineer',
    10: 'Information Security Specialist',
    11: 'Networking Engineer',
    12: 'Project Manager',
    13: 'Software Developer',
    14: 'Software Tester',
    15: 'Technical Writer'
}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # menerima input JSON dari Laravel / HTTP client
    print(data)
    input_values = data["features"]  # array 14 elemen
    
    input_data = np.array(input_values).reshape(1, -1)
    prediction = model.predict(input_data)
    result = job_titles[prediction[0]]
    
    return jsonify({"prediction": result})  

if __name__ == "__main__":
    app.run(port=5000, debug=True)
