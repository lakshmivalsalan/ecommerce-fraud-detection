"""
Suspicious Activity Detection: Flask web application for the mini project
"Detection of Suspicious Customer Activities in E-Commerce Using Machine Learning".

Run with:   python app.py      then open  http://127.0.0.1:5000
"""
import io
import re
import uuid
from datetime import datetime

import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_file, flash

from fraud_engine import FraudEngine, ip_to_number, TIERS, TIER_ACTION, TEST_TIERS

app = Flask(__name__)
app.secret_key = "suspicious-activity-mini-project"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit
app.config["TEMPLATES_AUTO_RELOAD"] = True           # pick up HTML changes without restarting

engine = FraudEngine()
RESULTS = {}          # last scored batches, kept in memory for download


def tier_summary(scored):
    total = len(scored)
    rows = []
    for t in TIERS:
        part = scored[scored["risk_tier"] == t]
        row = {"tier": t, "count": len(part), "share": 100 * len(part) / total if total else 0,
               "action": TIER_ACTION[t]}
        if "actual_fraud" in scored.columns:
            frauds = int(part["actual_fraud"].sum())
            row["frauds"] = frauds
            row["fraud_rate"] = 100 * frauds / len(part) if len(part) else 0
        rows.append(row)
    return rows


@app.route("/")
def home():
    return render_template("index.html", active="home")


# ---------------------------------------------------------------- validation
LIMITS = {"value": (1, 1000), "age": (18, 100), "devices": (1, 100)}
CHOICES = {"sex": ["M", "F"], "browser": ["Chrome", "IE", "Safari", "FireFox", "Opera"],
           "source": ["SEO", "Ads", "Direct"]}
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
IP_PATTERN = re.compile(r"^(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$")


def parse_date(text, label, errors):
    """Accept only the full format YYYY-MM-DD HH:MM:SS."""
    try:
        when = datetime.strptime(text.strip(), DATE_FORMAT)
    except ValueError:
        errors.append(f"{label} must be a full date and time like 2015-05-01 09:30:00.")
        return None
    if when.year < 2000 or when > datetime.now():
        errors.append(f"{label} must be between the year 2000 and today.")
        return None
    return when


def validate(form):
    """Check every field. Returns (clean values, list of error messages)."""
    errors, clean = [], {}

    value_text = form["value"].strip()
    if not re.fullmatch(r"\d+(\.\d{1,2})?", value_text):
        errors.append("Purchase value must be a number with at most 2 decimal places.")
    else:
        value = float(value_text)
        lo, hi = LIMITS["value"]
        if not lo <= value <= hi:
            errors.append(f"Purchase value must be between ${lo} and ${hi}.")
        clean["value"] = value

    for key, label in (("age", "Customer age"), ("devices", "Device account count")):
        text = form[key].strip()
        lo, hi = LIMITS[key]
        if not text.isdigit():
            errors.append(f"{label} must be a whole number.")
        elif not lo <= int(text) <= hi:
            errors.append(f"{label} must be between {lo} and {hi}.")
        else:
            clean[key] = int(text)

    for key, allowed in CHOICES.items():
        if form[key] not in allowed:
            errors.append(f"Please choose a valid {key}.")

    ip_text = form["ip"].strip()
    if not IP_PATTERN.match(ip_text):
        errors.append("IP address must have 4 numbers from 0 to 255 separated by dots, like 66.249.66.1.")
    else:
        clean["ip_num"] = ip_to_number(ip_text)

    signup = parse_date(form["signup"], "Signup time", errors)
    purchase = parse_date(form["purchase"], "Purchase time", errors)
    if signup and purchase and purchase < signup:
        errors.append("Purchase time cannot be before the signup time.")
    clean["signup"], clean["purchase"] = signup, purchase
    return clean, errors


@app.route("/check", methods=["GET", "POST"])
def check():
    form = {"value": "40", "age": "33", "sex": "M", "browser": "Chrome", "source": "SEO",
            "ip": "66.249.66.1", "signup": "2015-05-01 09:30:00",
            "purchase": "2015-06-12 18:45:00", "devices": "1"}
    result, errors = None, []
    if request.method == "POST":
        form.update({k: request.form.get(k, v) for k, v in form.items()})
        clean, errors = validate(form)
        if not errors:
            result = engine.score_one(pd.Timestamp(clean["signup"]), pd.Timestamp(clean["purchase"]),
                                      clean["value"], clean["age"], form["sex"], form["browser"],
                                      form["source"], clean["ip_num"], clean["devices"])
    return render_template("check.html", active="check", form=form, result=result,
                           errors=errors, cfg=engine.config, limits=LIMITS)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", active="batch", scored=None)

    try:
        if request.form.get("demo"):
            raw = engine.load_demo()
            if raw is None:
                flash("Fraud_Data.csv was not found, so the demo batch is not available.")
                return redirect(url_for("batch"))
            source_name = "Demo batch from Fraud_Data.csv"
        else:
            file = request.files.get("file")
            if not file or not file.filename.lower().endswith(".csv"):
                flash("Please choose a CSV file.")
                return redirect(url_for("batch"))
            raw = pd.read_csv(file)
            source_name = file.filename
        scored = engine.score_batch(raw)
    except ValueError as exc:
        flash(str(exc))
        return redirect(url_for("batch"))

    token = uuid.uuid4().hex
    RESULTS.clear()
    RESULTS[token] = scored
    queue = (scored[scored["risk_tier"] != "Low"]
             .sort_values("risk_score", ascending=False).head(100))
    return render_template("batch.html", active="batch", scored=scored, token=token,
                           summary=tier_summary(scored), queue=queue.to_dict("records"),
                           source_name=source_name, has_label="actual_fraud" in scored.columns)


@app.route("/download/<token>")
def download(token):
    scored = RESULTS.get(token)
    if scored is None:
        flash("That result has expired. Please score the batch again.")
        return redirect(url_for("batch"))
    buf = io.BytesIO(scored.to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name="scored_transactions.csv")


@app.route("/dashboard")
def dashboard():
    total = sum(v[0] for v in TEST_TIERS.values())
    tiers = [{"tier": t, "count": TEST_TIERS[t][0], "frauds": TEST_TIERS[t][1],
              "share": 100 * TEST_TIERS[t][0] / total,
              "rate": 100 * TEST_TIERS[t][1] / TEST_TIERS[t][0], "action": TIER_ACTION[t]}
             for t in TIERS]
    models = [
        ("Logistic Regression", 0.955, 0.996, 0.524, 0.686, 0.803, 0.671, False),
        ("Random Forest", 0.955, 0.996, 0.525, 0.687, 0.803, 0.665, False),
        ("XGBoost", 0.955, 0.989, 0.526, 0.687, 0.802, 0.673, False),
        ("Logistic Regression + periodic", 0.955, 0.996, 0.524, 0.686, 0.828, 0.670, False),
        ("Random Forest + periodic", 0.955, 0.998, 0.525, 0.688, 0.844, 0.714, False),
        ("XGBoost + periodic (final)", 0.955, 0.995, 0.525, 0.687, 0.851, 0.718, True),
    ]
    features = [("is_bot_speed", 0.8708), ("device_accounts_total", 0.0641),
                ("time_since_signup", 0.0060), ("source_Direct", 0.0055),
                ("country_grouped_India", 0.0020)]
    return render_template("dashboard.html", active="dashboard", tiers=tiers, models=models,
                           features=features, total=total)


if __name__ == "__main__":
    app.run(debug=False)