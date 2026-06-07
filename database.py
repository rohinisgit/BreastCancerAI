# database.py
# Handles all patient data storage using SQLite
# SQLite = a simple database stored as a single file (no server needed)

import sqlite3
import os
from datetime import datetime

DB_PATH = "breast_cancer_patients.db"

# ─── CREATE DATABASE AND TABLES ──────────────────────────────
def init_database():
    """
    Creates the database file and all tables if they don't exist.
    Run this once when the app starts.
    Tables:
      patients       — basic patient info (name, age, blood group etc.)
      questionnaire  — answers to intake questions
      scan_results   — AI risk scores per visit
      visit_history  — all past visits linked to patient
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Table 1: Patient master record
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id      TEXT PRIMARY KEY,
            full_name       TEXT NOT NULL,
            age             INTEGER,
            date_of_birth   TEXT,
            blood_group     TEXT,
            height_cm       REAL,
            weight_kg       REAL,
            address         TEXT,
            phone           TEXT,
            email           TEXT,
            emergency_contact TEXT,
            diagnosed_disease TEXT DEFAULT 'Under Evaluation',
            registration_date TEXT,
            last_checkup_date TEXT
        )
    """)

    # Table 2: Questionnaire answers (clinical risk factors)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS questionnaire (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id      TEXT,
            visit_date      TEXT,
            family_history  TEXT,       -- Yes / No / Unknown
            prior_biopsy    TEXT,       -- Yes / No
            hormonal_therapy TEXT,      -- Yes / No / Previously
            menopausal_status TEXT,     -- Pre / Post / Peri
            breast_pain     TEXT,       -- Yes / No
            nipple_discharge TEXT,      -- Yes / No
            skin_changes    TEXT,       -- Yes / No
            lump_detected   TEXT,       -- Yes / No / Uncertain
            smoking_history TEXT,       -- Yes / No / Former
            alcohol_use     TEXT,       -- Yes / No / Occasionally
            notes           TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )
    """)

    # Table 3: Scan and AI results per visit
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id      TEXT,
            visit_date      TEXT,
            risk_score      REAL,
            risk_category   TEXT,       -- LOW / MEDIUM / HIGH
            us_contribution REAL,       -- Ultrasound weight
            mammo_contribution REAL,    -- Mammography weight
            thermo_contribution REAL,   -- Thermography weight
            top_risk_factor TEXT,       -- e.g. "Dense Breast Tissue"
            recommendation  TEXT,
            doctor_notes    TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )
    """)

    conn.commit()
    conn.close()
    print("Database initialised:", DB_PATH)


# ─── PATIENT OPERATIONS ───────────────────────────────────────

def patient_exists(patient_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,))
    result = cursor.fetchone()
    conn.close()
    return result is not None

def register_patient(data: dict):
    """
    data keys: patient_id, full_name, age, date_of_birth, blood_group,
               height_cm, weight_kg, address, phone, email,
               emergency_contact, diagnosed_disease
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO patients VALUES (
            :patient_id, :full_name, :age, :date_of_birth, :blood_group,
            :height_cm, :weight_kg, :address, :phone, :email,
            :emergency_contact, :diagnosed_disease,
            :registration_date, :last_checkup_date
        )
    """, {
        **data,
        'registration_date': datetime.now().strftime('%Y-%m-%d'),
        'last_checkup_date': datetime.now().strftime('%Y-%m-%d')
    })
    conn.commit()
    conn.close()

def get_patient(patient_id):
    """Returns patient dict or None"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def update_last_checkup(patient_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE patients SET last_checkup_date=? WHERE patient_id=?",
        (datetime.now().strftime('%Y-%m-%d'), patient_id)
    )
    conn.commit()
    conn.close()

def update_diagnosis(patient_id, diagnosis):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE patients SET diagnosed_disease=? WHERE patient_id=?",
        (diagnosis, patient_id)
    )
    conn.commit()
    conn.close()

def get_all_patients():
    """Returns list of all patients (for search)"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT patient_id, full_name, age, last_checkup_date, diagnosed_disease "
        "FROM patients ORDER BY last_checkup_date DESC"
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─── QUESTIONNAIRE OPERATIONS ─────────────────────────────────

def save_questionnaire(patient_id, answers: dict):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO questionnaire (
            patient_id, visit_date, family_history, prior_biopsy,
            hormonal_therapy, menopausal_status, breast_pain,
            nipple_discharge, skin_changes, lump_detected,
            smoking_history, alcohol_use, notes
        ) VALUES (
            :patient_id, :visit_date, :family_history, :prior_biopsy,
            :hormonal_therapy, :menopausal_status, :breast_pain,
            :nipple_discharge, :skin_changes, :lump_detected,
            :smoking_history, :alcohol_use, :notes
        )
    """, {'patient_id': patient_id,
          'visit_date': datetime.now().strftime('%Y-%m-%d'), **answers})
    conn.commit()
    conn.close()

def get_latest_questionnaire(patient_id):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM questionnaire WHERE patient_id=? "
        "ORDER BY visit_date DESC LIMIT 1", (patient_id,)
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


# ─── SCAN RESULTS OPERATIONS ──────────────────────────────────

def save_scan_result(patient_id, result: dict):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO scan_results (
            patient_id, visit_date, risk_score, risk_category,
            us_contribution, mammo_contribution, thermo_contribution,
            top_risk_factor, recommendation, doctor_notes
        ) VALUES (
            :patient_id, :visit_date, :risk_score, :risk_category,
            :us_contribution, :mammo_contribution, :thermo_contribution,
            :top_risk_factor, :recommendation, :doctor_notes
        )
    """, {'patient_id': patient_id,
          'visit_date': datetime.now().strftime('%Y-%m-%d'), **result})
    conn.commit()
    conn.close()

def get_visit_history(patient_id):
    """Returns all past scan results for a patient, newest first"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM scan_results WHERE patient_id=? "
        "ORDER BY visit_date DESC", (patient_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_risk_scores_for_chart(patient_id):
    """Returns (dates, scores) lists for trajectory chart"""
    history = get_visit_history(patient_id)
    history.reverse()  # oldest first for chart
    dates  = [h['visit_date']  for h in history]
    scores = [h['risk_score']  for h in history]
    return dates, scores


# ─── SEED DEMO DATA ───────────────────────────────────────────

def seed_demo_patients():
    """
    Adds 3 demo patients so the system works out of the box.
    Call this once during first run.
    """
    if patient_exists("PT-2025-001"):
        return  # already seeded

    # Demo Patient 1 — High risk, rising history
    register_patient({
        'patient_id': 'PT-2025-001', 'full_name': 'Priya Sharma',
        'age': 54, 'date_of_birth': '1971-03-15',
        'blood_group': 'B+', 'height_cm': 162.0, 'weight_kg': 68.5,
        'address': '14, Anna Nagar, Chennai - 600040',
        'phone': '9841023456', 'email': 'priya.sharma@email.com',
        'emergency_contact': 'Raj Sharma - 9841023457',
        'diagnosed_disease': 'Under Evaluation'
    })
    for date, score in [
        ('2023-06-01', 18.0), ('2023-09-01', 22.5), ('2023-12-01', 29.0),
        ('2024-03-01', 38.0), ('2024-06-01', 52.0), ('2024-09-01', 63.5),
        ('2024-12-01', 72.0)
    ]:
        save_scan_result('PT-2025-001', {
            'visit_date': date, 'risk_score': score,
            'risk_category': 'HIGH' if score>66 else 'MEDIUM' if score>33 else 'LOW',
            'us_contribution': 0.35, 'mammo_contribution': 0.44,
            'thermo_contribution': 0.21,
            'top_risk_factor': 'Dense Breast Tissue',
            'recommendation': 'Biopsy recommended' if score>66 else 'Follow-up in 3 months',
            'doctor_notes': 'Patient compliant with screening schedule'
        })

    # Demo Patient 2 — Medium risk, stable
    register_patient({
        'patient_id': 'PT-2025-002', 'full_name': 'Meena Krishnan',
        'age': 42, 'date_of_birth': '1983-07-22',
        'blood_group': 'O+', 'height_cm': 158.0, 'weight_kg': 61.0,
        'address': '7, T Nagar, Chennai - 600017',
        'phone': '9884012345', 'email': 'meena.k@email.com',
        'emergency_contact': 'Suresh Krishnan - 9884012346',
        'diagnosed_disease': 'Benign Cyst - Monitoring'
    })
    for date, score in [
        ('2024-01-15', 28.0), ('2024-07-15', 34.0), ('2025-01-15', 41.0)
    ]:
        save_scan_result('PT-2025-002', {
            'visit_date': date, 'risk_score': score,
            'risk_category': 'MEDIUM' if score>33 else 'LOW',
            'us_contribution': 0.40, 'mammo_contribution': 0.38,
            'thermo_contribution': 0.22,
            'top_risk_factor': 'Prior Biopsy History',
            'recommendation': 'Follow-up in 6 months',
            'doctor_notes': 'Stable benign cyst observed'
        })

    # Demo Patient 3 — Low risk, routine
    register_patient({
        'patient_id': 'PT-2025-003', 'full_name': 'Lakshmi Venkat',
        'age': 36, 'date_of_birth': '1989-11-05',
        'blood_group': 'A+', 'height_cm': 155.0, 'weight_kg': 55.0,
        'address': '22, Adyar, Chennai - 600020',
        'phone': '9962034567', 'email': 'lakshmi.v@email.com',
        'emergency_contact': 'Venkat R - 9962034568',
        'diagnosed_disease': 'No Abnormality Detected'
    })
    save_scan_result('PT-2025-003', {
        'visit_date': '2025-02-20', 'risk_score': 14.0,
        'risk_category': 'LOW',
        'us_contribution': 0.33, 'mammo_contribution': 0.42,
        'thermo_contribution': 0.25,
        'top_risk_factor': 'Age Factor',
        'recommendation': 'Routine annual screening',
        'doctor_notes': 'No abnormalities. Continue routine screening.'
    })

    print("Demo patients seeded successfully.")


if __name__ == '__main__':
    init_database()
    seed_demo_patients()
    print("All patients:", [p['patient_id'] for p in get_all_patients()])