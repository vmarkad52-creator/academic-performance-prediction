# Academic Performance Prediction System

A Flask web application for managing student records and estimating final academic marks using Random Forest regression and performance bands using Random Forest classification.

## Features
- Admin authentication and password change
- Dashboard with student totals, average predicted marks, at-risk count and charts
- Add/search/delete student records
- Live prediction form with guidance based on the predicted performance band
- Prediction history and analytics
- SQLite database created automatically on first run

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Start the app: `python app.py`
6. Visit http://127.0.0.1:5000

## Default administrator
- Username: [Do not publish]
- Password: [Do not publish]
  
Change this password immediately in **Settings**. You can set a different initial password with the `ADMIN_PASSWORD` environment variable before the first launch. Set a strong `SECRET_KEY` environment variable before deployment.

## Model and dataset
The included `data/student_performance.csv` is a synthetic demonstration dataset. The app trains Random Forest models at startup. It uses attendance, study hours, previous marks, assignment score and internal marks to predict final marks and a performance category. The included dataset is for demonstrating the end-to-end workflow; it is not evidence of real-world predictive accuracy. For an actual institution deployment, obtain consent, use representative historical data, validate on a held-out cohort, check for bias, and follow applicable student-data privacy rules.

Performance bands used in the demo:
- Poor: below 40
- Average: 40–59.9
- Good: 60–79.9
- Excellent: 80–100

The dashboard model metrics are calculated on a random holdout split of the included sample data. They will vary if the dataset changes. Avoid using predictions as the sole basis for consequential decisions about students.

## Replace the sample data
Replace `data/student_performance.csv` with an appropriately consented and anonymized dataset using these exact columns:
`attendance,study_hours,previous_marks,assignment_score,internal_marks,final_marks`
All score columns are on a 0–100 scale; study_hours is 0–16 hours per day.

## Project structure
- `app.py` - Flask routes, database and model training/prediction
- `data/student_performance.csv` - demonstration training data
- `templates/` - Jinja HTML pages
- `static/` - CSS and JavaScript
- `instance/` - SQLite database (created automatically)
