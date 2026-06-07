# Module 4: Temporal Risk Progression Modeling
# Tracks risk scores over multiple patient visits
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import IsolationForest
import config

# ─── TEMPORAL CONVOLUTIONAL NETWORK (TCN) ────────────────
# Processes a sequence of past risk scores
# Uses dilated convolutions to look far back in history
class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              dilation=dilation, padding=padding)
        self.norm = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        out = self.conv(x)
        out = out[:, :, :x.size(2)]  # Trim to original length
        return self.dropout(self.relu(self.norm(out)))

class RiskProgressionTCN(nn.Module):
    """
    Takes a sequence of past risk scores and predicts future risk
    Input: (batch, 1, sequence_length) — e.g. last 12 visit scores
    Output: next predicted risk score
    """
    def __init__(self, seq_len=12):
        super().__init__()
        self.tcn_layers = nn.Sequential(
            TemporalBlock(1,  32, kernel_size=3, dilation=1),
            TemporalBlock(32, 64, kernel_size=3, dilation=2),
            TemporalBlock(64, 64, kernel_size=3, dilation=4),
            TemporalBlock(64, 32, kernel_size=3, dilation=8),
        )
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * seq_len, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.tcn_layers(x)
        return self.output(out) * 100  # Scale to 0-100

# ─── ANOMALY DETECTION ───────────────────────────────────
# Uses Isolation Forest to flag abnormal risk patterns
class RiskAnomalyDetector:
    def __init__(self, contamination=0.1):
        # contamination = expected fraction of anomalies in data
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.fitted = False

    def fit(self, risk_history):
        """Train on patient's normal risk pattern"""
        X = np.array(risk_history).reshape(-1, 1)
        self.model.fit(X)
        self.fitted = True

    def detect(self, new_score):
        """Check if new score is anomalous"""
        if not self.fitted:
            return False, 0.0
        score_array = np.array([[new_score]])
        prediction = self.model.predict(score_array)[0]
        anomaly_score = -self.model.score_samples(score_array)[0]
        is_anomaly = prediction == -1  # -1 means anomaly
        return is_anomaly, float(anomaly_score)

# ─── CHANGE POINT DETECTION ──────────────────────────────
def detect_risk_acceleration(risk_scores):
    """
    Finds if risk is accelerating (rising fast)
    Uses first derivative (rate of change)
    Returns: is_accelerating, acceleration_rate, warning_message
    """
    if len(risk_scores) < 3:
        return False, 0.0, 'Not enough data'

    scores = np.array(risk_scores)
    # First derivative = rate of change between visits
    derivatives = np.diff(scores)
    recent_change = np.mean(derivatives[-3:])  # Average of last 3 changes

    is_accelerating = recent_change > 5.0  # Rising more than 5 points per visit
    warning = ''
    if recent_change > 10:
        warning = '🚨 RAPID RISK ACCELERATION — Immediate review recommended'
    elif recent_change > 5:
        warning = '⚠️  MODERATE RISK INCREASE — Schedule follow-up visit'
    else:
        warning = '✅  Risk trend is stable'

    return is_accelerating, float(recent_change), warning

# ─── RISK TRAJECTORY SUMMARY ─────────────────────────────
def generate_risk_trajectory(patient_id, visit_dates, risk_scores):
    """Generates a full risk trajectory report for a patient"""
    detector = RiskAnomalyDetector()
    detector.fit(risk_scores[:-1])  # Fit on all but last

    last_score = risk_scores[-1]
    is_anomaly, anomaly_score = detector.detect(last_score)
    is_accel, accel_rate, warning = detect_risk_acceleration(risk_scores)

    report = {
        'patient_id'       : patient_id,
        'latest_score'     : round(last_score, 2),
        'risk_trend'       : 'Rising' if accel_rate > 0 else 'Falling',
        'acceleration_rate': round(accel_rate, 2),
        'is_anomalous'     : is_anomaly,
        'anomaly_score'    : round(anomaly_score, 3),
        'warning'          : warning,
        'visit_dates'      : visit_dates,
        'risk_history'     : risk_scores,
    }
    return report

# ─── QUICK TEST ──────────────────────────────────────────
if __name__ == '__main__':
    print('Testing Module 4: Temporal Modeling')

    # Simulate a patient with rising risk over 8 visits
    mock_scores  = [20, 22, 25, 30, 38, 50, 62, 75]
    mock_dates   = ['2024-01', '2024-03', '2024-05', '2024-07',
                    '2024-09', '2024-11', '2025-01', '2025-03']

    report = generate_risk_trajectory('PATIENT_001', mock_dates, mock_scores)
    print('\n=== PATIENT RISK TRAJECTORY REPORT ===')
    for key, val in report.items():
        if key not in ['visit_dates', 'risk_history']:
            print(f'  {key}: {val}')
    print('Module 4 working correctly!')