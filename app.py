import os
import sqlite3
from functools import wraps
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, session, g
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "instance", "academic_performance.db")
DATASET = os.path.join(BASE_DIR, "data", "student_performance.csv")
app = Flask(__name__)
@app.after_request
def add_google_verification(response):
    if response.content_type.startswith("text/html"):
        html = response.get_data(as_text=True)
        tag = '<meta name="google-site-verification" content="9dFYEmpKsAe5hdkci8sY85feoFdSJ-8RasaVlf8La5U" />'
        if "</head>" in html and tag not in html:
            html = html.replace("</head>", tag + "</head>", 1)
            response.set_data(html)
    return response
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-key-before-deployment")
FEATURES = ["attendance", "study_hours", "previous_marks", "assignment_score", "internal_marks"]
model_reg = None
model_clf = None
model_metrics = {}

def get_db():
    if "db" not in g:
        os.makedirs(os.path.dirname(DATABASE), exist_ok=True)
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_error):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    os.makedirs(os.path.dirname(DATABASE), exist_ok=True)
    db = sqlite3.connect(DATABASE)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS admins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        department TEXT DEFAULT '',
        year TEXT DEFAULT '',
        attendance REAL NOT NULL,
        study_hours REAL NOT NULL,
        previous_marks REAL NOT NULL,
        assignment_score REAL NOT NULL,
        internal_marks REAL NOT NULL,
        predicted_marks REAL,
        performance TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        student_name TEXT NOT NULL,
        predicted_marks REAL NOT NULL,
        performance TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """)
    existing = db.execute("SELECT id FROM admins WHERE username='admin'").fetchone()
    if not existing:
        db.execute("INSERT INTO admins(username,password_hash) VALUES(?,?)",
                   ("admin", generate_password_hash(os.environ.get("ADMIN_PASSWORD", "Admin@123"))))
    db.commit()
    db.close()

def train_models():
    global model_reg, model_clf, model_metrics
    if not os.path.exists(DATASET):
        raise FileNotFoundError("Training dataset is missing. See data/student_performance.csv.")
    data = pd.read_csv(DATASET)
    X = data[FEATURES]
    y = data["final_marks"].clip(0, 100)
    labels = pd.cut(y, bins=[-1, 39.99, 59.99, 79.99, 100],
                    labels=["Poor", "Average", "Good", "Excellent"]).astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    reg = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("model", RandomForestRegressor(n_estimators=180, random_state=42, min_samples_leaf=2))])
    reg.fit(X_train, y_train)
    clf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("model", RandomForestClassifier(n_estimators=180, random_state=42, min_samples_leaf=2,
                                                     class_weight="balanced"))])
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)
    clf.fit(Xc_train, yc_train)
    model_reg, model_clf = reg, clf
    model_metrics = {
        "mae": round(float(mean_absolute_error(y_test, reg.predict(X_test))), 2),
        "accuracy": round(float(accuracy_score(yc_test, clf.predict(Xc_test))) * 100, 1)
    }

def classify_marks(marks):
    if marks < 40: return "Poor"
    if marks < 60: return "Average"
    if marks < 80: return "Good"
    return "Excellent"

def predict(values):
    frame = pd.DataFrame([values], columns=FEATURES)
    marks = float(np.clip(model_reg.predict(frame)[0], 0, 100))
    category = str(model_clf.predict(frame)[0])
    return round(marks, 1), category

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "admin_id" not in session:
            return redirect(url_for("login", next=request.path))
        return fn(*args, **kwargs)
    return wrapper

@app.route("/")
def home():
    if "admin_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html", landing=True)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        admin = get_db().execute("SELECT * FROM admins WHERE username=?", (username,)).fetchone()
        if admin and check_password_hash(admin["password_hash"], password):
            session.clear()
            session["admin_id"] = admin["id"]
            session["username"] = admin["username"]
            return redirect(request.args.get("next") or url_for("dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("login.html", landing=False)

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    total = db.execute("SELECT COUNT(*) n FROM students").fetchone()["n"]
    avg = db.execute("SELECT AVG(predicted_marks) n FROM students WHERE predicted_marks IS NOT NULL").fetchone()["n"] or 0
    risk = db.execute("SELECT COUNT(*) n FROM students WHERE performance IN ('Poor','Average')").fetchone()["n"]
    recent = db.execute("SELECT * FROM students ORDER BY id DESC LIMIT 6").fetchall()
    distribution = db.execute("""SELECT performance, COUNT(*) count FROM students
                                  WHERE performance IS NOT NULL GROUP BY performance""").fetchall()
    dept = db.execute("""SELECT COALESCE(NULLIF(department,''),'Not specified') department,
                         ROUND(AVG(predicted_marks),1) average FROM students
                         WHERE predicted_marks IS NOT NULL GROUP BY department ORDER BY average DESC""").fetchall()
    return render_template("dashboard.html", total=total, avg=round(avg,1), risk=risk,
                           recent=recent, distribution=distribution, dept=dept, metrics=model_metrics)

@app.route("/students")
@login_required
def students():
    q = request.args.get("q", "").strip()
    db = get_db()
    if q:
        rows = db.execute("""SELECT * FROM students WHERE name LIKE ? OR student_id LIKE ? OR department LIKE ?
                             ORDER BY id DESC""", (f"%{q}%", f"%{q}%", f"%{q}%")).fetchall()
    else:
        rows = db.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    return render_template("students.html", students=rows, q=q)

@app.route("/students/add", methods=["GET", "POST"])
@login_required
def add_student():
    if request.method == "POST":
        try:
            sid = request.form["student_id"].strip()
            name = request.form["name"].strip()
            values = [float(request.form[k]) for k in FEATURES]
            if not sid or not name: raise ValueError("Student ID and name are required.")
            limits = [(0,100),(0,16),(0,100),(0,100),(0,100)]
            for value, (lo, hi) in zip(values, limits):
                if not lo <= value <= hi: raise ValueError("Please enter valid values within the displayed ranges.")
            marks, category = predict(values)
            db = get_db()
            db.execute("""INSERT INTO students(student_id,name,department,year,attendance,study_hours,
                          previous_marks,assignment_score,internal_marks,predicted_marks,performance,created_at)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (sid,name,request.form.get("department","").strip(),request.form.get("year",""),
                        *values,marks,category,datetime.now().strftime("%Y-%m-%d %H:%M")))
            db.execute("""INSERT INTO predictions(student_id,student_name,predicted_marks,performance,created_at)
                          VALUES(?,?,?,?,?)""", (sid,name,marks,category,datetime.now().strftime("%Y-%m-%d %H:%M")))
            db.commit()
            flash(f"Student added. Predicted final score: {marks}/100 ({category}).", "success")
            return redirect(url_for("students"))
        except sqlite3.IntegrityError:
            flash("That Student ID already exists. Use a unique ID.", "danger")
        except (ValueError, KeyError):
            flash("Please complete all fields with valid numeric values.", "danger")
    return render_template("student_form.html")

@app.route("/students/<int:student_pk>/delete", methods=["POST"])
@login_required
def delete_student(student_pk):
    db = get_db()
    row = db.execute("SELECT student_id FROM students WHERE id=?", (student_pk,)).fetchone()
    if row:
        db.execute("DELETE FROM students WHERE id=?", (student_pk,))
        db.commit()
        flash("Student record deleted.", "success")
    return redirect(url_for("students"))

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict_page():
    result = None
    if request.method == "POST":
        try:
            values = [float(request.form[k]) for k in FEATURES]
            limits = [(0,100),(0,16),(0,100),(0,100),(0,100)]
            if any(not lo <= v <= hi for v,(lo,hi) in zip(values,limits)):
                raise ValueError()
            marks, category = predict(values)
            result = {"marks": marks, "category": category,
                      "advice": {
                          "Poor": "Arrange an individual meeting, review learning gaps, and create a focused support plan.",
                          "Average": "Encourage a consistent study routine, practice tests, and regular assignment feedback.",
                          "Good": "Reinforce effective study habits and target the topics with the most room for improvement.",
                          "Excellent": "Maintain current habits and consider enrichment or peer-mentoring opportunities."
                      }[category]}
        except (ValueError, KeyError):
            flash("Enter valid numeric values for all academic indicators.", "danger")
    return render_template("predict.html", result=result)

@app.route("/history")
@login_required
def history():
    rows = get_db().execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 100").fetchall()
    return render_template("history.html", predictions=rows)

@app.route("/analytics")
@login_required
def analytics():
    db = get_db()
    rows = db.execute("""SELECT performance, COUNT(*) count FROM students
                         WHERE performance IS NOT NULL GROUP BY performance""").fetchall()
    departments = db.execute("""SELECT COALESCE(NULLIF(department,''),'Not specified') department,
                                 ROUND(AVG(predicted_marks),1) average FROM students
                                 WHERE predicted_marks IS NOT NULL GROUP BY department""").fetchall()
    return render_template("analytics.html", distribution=rows, departments=departments)

@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        current = request.form.get("current_password","")
        new = request.form.get("new_password","")
        admin = get_db().execute("SELECT * FROM admins WHERE id=?", (session["admin_id"],)).fetchone()
        if not check_password_hash(admin["password_hash"], current):
            flash("Current password is incorrect.", "danger")
        elif len(new) < 8:
            flash("New password must be at least 8 characters.", "danger")
        else:
            get_db().execute("UPDATE admins SET password_hash=? WHERE id=?",
                             (generate_password_hash(new), session["admin_id"]))
            get_db().commit()
            flash("Password updated successfully.", "success")
            return redirect(url_for("settings"))
    return render_template("settings.html")

@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": model_reg is not None}

if __name__ == "__main__":
    init_db()
    train_models()
    app.run(debug=os.environ.get("FLASK_DEBUG", "0") == "1", host="127.0.0.1", port=5000)
