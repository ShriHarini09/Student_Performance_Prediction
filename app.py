from flask import Flask,render_template,request
import numpy as np
import pickle 

app=Flask(__name__)
model=pickle.load(open("model.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict',methods=['POST'])

def predict():
    name=request.form['stu_name']
    study_hour=float(request.form['study_hour'])
    attendence=float(request.form['attendence'])
    prev_mark=float(request.form['prev_mark'])
    assign_mark=float(request.form['assign_mark'])
    txt_sleep=float(request.form['txt_sleep'])

    data=np.array([[study_hour,attendence,prev_mark,assign_mark,txt_sleep]])

    expected_score=(prev_mark+assign_mark+attendence)/3

    prediction=model.predict(data)

    if expected_score>=80:
        performance="Excellent"

    elif expected_score>=60:
        performance="Good"

    elif expected_score>=40:
        performance="Average"
    
    else:
        performance="Poor"

    return render_template("result.html",name=name,prediction=prediction,score=round(expected_score,2),performance=performance)



if __name__=="__main__":
    app.run(debug=True)
