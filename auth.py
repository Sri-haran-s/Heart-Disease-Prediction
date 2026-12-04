from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from flask import request, render_template, redirect, url_for, flash
import sqlite3

# Simple User object for Flask-Login
class User(UserMixin):
    def __init__(self, id_, username, password_hash):
        self.id = id_
        self.username = username
        self.password_hash = password_hash

    def get_id(self):
        return str(self.id)

# Initialize login manager with user loader
def init_login_manager(login_manager, db_path):
    @login_manager.user_loader
    def load_user(user_id):
        conn = sqlite3.connect(db_path, check_same_thread=False)
        cur = conn.cursor()
        cur.execute("SELECT id, username, password_hash FROM users WHERE id=?", (int(user_id),))
        row = cur.fetchone()
        if row:
            return User(row[0], row[1], row[2])
        return None

# Register route creation function (attach to app)
def register_route(app, db_path):
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username").strip().lower()
            password = request.form.get("password")
            password2 = request.form.get("password2")
            if not username or not password:
                flash("Username and password required.", "danger")
                return redirect(url_for("register"))
            if password != password2:
                flash("Passwords do not match.", "danger")
                return redirect(url_for("register"))
            # insert into DB
            conn = sqlite3.connect(db_path, check_same_thread=False)
            cur = conn.cursor()
            from werkzeug.security import generate_password_hash
            pw_hash = generate_password_hash(password)
            try:
                cur.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, pw_hash))
                conn.commit()
                flash("Registration successful. Please log in.", "success")
                return redirect(url_for("login"))
            except Exception as e:
                flash("Username already exists or error.", "danger")
                return redirect(url_for("register"))
        return render_template("register.html")

def login_route(app, db_path):
    @app.route("/login", methods=["GET", "POST"])
    def login():
        from flask_login import login_user
        if request.method == "POST":
            username = request.form.get("username").strip().lower()
            password = request.form.get("password")
            conn = sqlite3.connect(db_path, check_same_thread=False)
            cur = conn.cursor()
            cur.execute("SELECT id, username, password_hash FROM users WHERE username=?", (username,))
            row = cur.fetchone()
            if not row:
                flash("Invalid credentials.", "danger")
                return redirect(url_for("login"))
            user = User(row[0], row[1], row[2])
            from werkzeug.security import check_password_hash
            if check_password_hash(user.password_hash, password):
                login_user(user)
                flash("Logged in successfully.", "success")
                return redirect(url_for("dashboard"))
            else:
                flash("Invalid credentials.", "danger")
                return redirect(url_for("login"))
        return render_template("login.html")
