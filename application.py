from flask import Flask,render_template,request
import pickle
import numpy as np

application = Flask(__name__)
app=application

with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
      return render_template('template.html')

@app.route('/predict', methods=['GET','POST'])
def predict():
    # Extract values from the form
    features = [
        float(request.form['age']),
        float(request.form['sex']),
        float(request.form['bmi']),
        float(request.form['bp']),
        float(request.form['s1']),
        float(request.form['s2']),
        float(request.form['s3']),
        float(request.form['s4']),
        float(request.form['s5']),
        float(request.form['s6'])
    ]

   
    data = np.array(features).reshape(1, -1)


    prediction = model.predict(data)[0]

    return render_template('result.html', prediction=prediction)
    


if __name__=="__main__":
        app.run(host="0.0.0.0",port=5000,debug=True)