import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from flask import (
    Flask, render_template, redirect, url_for,
    request, flash, send_file, jsonify
)
from flask_login import (
    LoginManager, login_required,
    logout_user, current_user
)

import sqlite3
from auth import User, init_login_manager, register_route, login_route
from database import init_db, get_db
from model import load_or_train_model, predict_proba_single
from datetime import datetime
import pytz
import io
import random

import cv2
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = "change_this_to_a_random_secret"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "instance/heartcare.db")
MODEL_PATH = os.path.join(BASE_DIR, "model/model.pkl")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "CNN.model")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
IMAGE_DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMG_SIZE = 50
CLASS_NAMES = sorted(os.listdir(IMAGE_DATA_DIR))


SICK_SOLUTIONS = [
    "Consult a certified cardiologist immediately.",
    "Maintain a low-sodium and low-fat heart diet.",
    "Avoid smoking and alcohol consumption.",
    "Engage in light physical activity such as walking.",
    "Monitor blood pressure and heart rate regularly.",
    "Reduce stress using meditation or breathing exercises.",
    "Ensure proper sleep of 7–8 hours daily.",
    "Avoid fried and processed foods.",
    "Undergo routine ECG and cardiac checkups.",
    "Follow prescribed medications strictly."
]


init_db(DB_PATH)

login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.init_app(app)
init_login_manager(login_manager, DB_PATH)


ml_model = load_or_train_model(MODEL_PATH)
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)


@app.context_processor
def inject_now():
    india = pytz.timezone("Asia/Kolkata")
    return {"now": datetime.now(india)}


@app.route("/")
def home():
    return render_template("home.html")

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")

@app.route("/about")
def about():
    return render_template("about.html")

register_route(app, DB_PATH)
login_route(app, DB_PATH)

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Logged out successfully", "info")
    return redirect(url_for("home"))


@app.route("/history")
@login_required
def history():
    return render_template("history.html")

# ==================================================
# HEART DATA PREDICTION
# ==================================================
@app.route("/heart-predict", methods=["GET", "POST"])
@login_required
def heart_predict():

    if request.method == "POST":
        try:
            age = float(request.form.get("age"))
            gender = 0 if request.form.get("gender") == "Male" else 1
            weight = float(request.form.get("weight"))
            height = float(request.form.get("height"))
            ap_hi = float(request.form.get("ap_hi"))
            ap_lo = float(request.form.get("ap_lo"))

            chol_map = {"Normal": 1, "Above normal": 2, "Well above normal": 3}
            gluc_map = {"Normal": 1, "Above normal": 2, "Well above normal": 3}

            chol = chol_map.get(request.form.get("chol"), 1)
            gluc = gluc_map.get(request.form.get("gluc"), 1)

            smoke = 1 if request.form.get("smoke") == "Yes" else 0
            alco = 1 if request.form.get("alco") == "Yes" else 0
            active = 1 if request.form.get("active") == "Yes" else 0

            features = [
                age, gender, height, weight,
                ap_hi, ap_lo, chol, gluc,
                smoke, alco, active, 0, 0
            ]

            proba = predict_proba_single(ml_model, features)
            risk_percent = round(proba * 100, 2)
            label = "High Risk" if proba >= 0.6 else "Low Risk"

            conn = get_db(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO predictions
                (user_id, features, probability, label, created_at)
                VALUES (?, ?, ?, ?, datetime('now','localtime'))
            """, (
                current_user.id,
                ",".join(map(str, features)),
                proba,
                label
            ))
            conn.commit()

            return render_template(
                "heart_predict_result.html",
                risk=risk_percent,
                label=label
            )

        except Exception as e:
            print(e)
            flash("Invalid input values", "danger")
            return redirect(url_for("heart_predict"))

    return render_template("heart_predict.html")

# ==================================================
# IMAGE PREPROCESSING
# ==================================================
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    return img.reshape(1, IMG_SIZE, IMG_SIZE, 3)

# ==================================================
# IMAGE PREDICTION
# ==================================================
@app.route("/image-predict", methods=["GET", "POST"])
@login_required
def image_predict():

    if request.method == "POST":

        if "image" not in request.files:
            flash("No image uploaded", "danger")
            return redirect(request.url)

        file = request.files["image"]
        if file.filename == "":
            flash("No image selected", "danger")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        img = preprocess_image(filepath)
        if img is None:
            flash("Invalid image file", "danger")
            return redirect(request.url)

        preds = cnn_model.predict(img)
        idx = int(np.argmax(preds))
        confidence = round(float(np.max(preds)) * 100, 2)
        predicted_class = CLASS_NAMES[idx]

        is_sick = False
        solutions = None

        if predicted_class.lower() in ["sick", "disease", "abnormal", "heart_disease"]:
            is_sick = True
            solutions = random.sample(SICK_SOLUTIONS, 3)

        conn = get_db(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO image_predictions
            (user_id, image_name, predicted_class, confidence, created_at)
            VALUES (?, ?, ?, ?, datetime('now','localtime'))
        """, (
            current_user.id,
            filename,
            predicted_class,
            confidence
        ))
        conn.commit()

        return render_template(
            "image_predict_result.html",
            predicted_class=predicted_class,
            confidence=confidence,
            image_name=filename,
            is_sick=is_sick,
            solutions=solutions
        )

    return render_template("image_predict.html")

# ==================================================
# API – HEART HISTORY
# ==================================================
@app.route("/api/history-data")
@login_required
def api_history_data():
    conn = get_db(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, created_at, probability, label
        FROM predictions
        WHERE user_id=?
        ORDER BY created_at DESC
        LIMIT 50
    """, (current_user.id,))
    rows = cur.fetchall()

    return jsonify([
        {
            "id": r[0],
            "created_at": r[1],
            "probability": round(float(r[2]) * 100, 2),
            "label": r[3]
        } for r in rows
    ])

# ==================================================
# API – IMAGE HISTORY
# ==================================================
@app.route("/api/image-history")
@login_required
def api_image_history():
    conn = get_db(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT image_name, predicted_class, confidence, created_at
        FROM image_predictions
        WHERE user_id=?
        ORDER BY created_at DESC
    """, (current_user.id,))
    rows = cur.fetchall()

    return jsonify([
        {
            "image": r[0],
            "predicted_class": r[1],
            "confidence": r[2],
            "created_at": r[3]
        } for r in rows
    ])

# ==================================================
# REPORT DOWNLOAD (TXT – ORIGINAL STYLE)
# ==================================================
@app.route("/report/<int:pred_id>/pdf")
@login_required
def download_report(pred_id):

    conn = get_db(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        SELECT created_at, features, probability, label
        FROM predictions
        WHERE id=? AND user_id=?
    """, (pred_id, current_user.id))
    heart = cur.fetchone()

    if not heart:
        flash("Report not found", "warning")
        return redirect(url_for("history"))

    report_text = f"""
HEARTCARE AI – COMBINED HEALTH REPORT

User        : {current_user.username}
Date        : {heart[0]}

Heart Risk  : {round(float(heart[2]) * 100, 2)} %
Label       : {heart[3]}
Features    : {heart[1]}

Generated by HeartCare AI
"""

    return send_file(
        io.BytesIO(report_text.encode("utf-8")),
        mimetype="text/plain",
        as_attachment=True,
        download_name=f"report_{pred_id}.txt"
    )

# ==================================================
# RUN SERVER
# ==================================================
if __name__ == "__main__":
    app.run(debug=True)
