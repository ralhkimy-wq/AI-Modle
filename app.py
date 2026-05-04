import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# تحميل البيانات
data = pd.read_csv(r"D:\applction\appr\appr\diabetes.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# توحيد القياس
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# تدريب النموذج
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model saved successfully!")

from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# تحميل النموذج والـ scaler
import os
import pickle

BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "model.pkl")

model = pickle.load(open(model_path, "rb"))
import os
import pickle

BASE_DIR = os.path.dirname(__file__)

model = pickle.load(open(os.path.join(BASE_DIR,"model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR,"scaler.pkl"), "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # جمع القيم من الفورم
        pregnancies = float(request.form.get("pregnancies"))
        glucose = float(request.form.get("glucose"))
        bloodpressure = float(request.form.get("bloodpressure"))
        skinthickness = float(request.form.get("skinthickness"))
        insulin = float(request.form.get("insulin"))
        bmi = float(request.form.get("bmi"))
        dpf = float(request.form.get("dpf"))
        age = float(request.form.get("age"))

        # تجهيز البيانات للتنبؤ
        data = [pregnancies, glucose, bloodpressure, skinthickness,
                insulin, bmi, dpf, age]

        data_scaled = scaler.transform([data])
        prediction = model.predict(data_scaled)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
