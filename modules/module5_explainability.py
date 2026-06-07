# module5_explainability.py
# Module 5: Explainability, Visualization, and Clinical Reporting
# Generates: Grad-CAM heatmaps, SHAP feature importance, text reports
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2
from PIL import Image
import os
import config

# ─── GRAD-CAM IMPLEMENTATION ─────────────────────────────
# Grad-CAM highlights which REGIONS of the image caused the high risk
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor):
        self.model.eval()
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        self.model.zero_grad()
        output.backward(gradient=torch.ones_like(output))

        # Pool gradients across channels
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        # Normalize to 0-1
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy()

# ─── SAVE HEATMAP ON IMAGE ───────────────────────────────
def save_gradcam_heatmap(original_image_path, cam_array, output_path, risk_score):
    """Overlays the Grad-CAM heatmap on the original image and saves it"""
    # Load original image
    img = cv2.imread(original_image_path)
    img = cv2.resize(img, (224, 224))

    # Resize CAM to match image
    cam_resized = cv2.resize(cam_array, (224, 224))

    # Convert to heatmap (blue=safe, red=high risk)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Overlay heatmap on original image
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = (0.6 * img_rgb + 0.4 * heatmap).astype(np.uint8)

    # Create figure with original + heatmap + overlay
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Breast Cancer Risk Analysis — Score: {risk_score:.1f}/100',
                 fontsize=14, fontweight='bold', color='darkred')

    axes[0].imshow(img_rgb);     axes[0].set_title('Original Image')
    axes[1].imshow(cam_resized, cmap='hot');   axes[1].set_title('Risk Map')
    axes[2].imshow(overlay);     axes[2].set_title('Overlay')
    for ax in axes: ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Heatmap saved to: {output_path}')

# ─── FEATURE IMPORTANCE CHART ────────────────────────────
def plot_feature_importance(feature_names, feature_values, output_path, patient_id):
    """Creates a bar chart showing which clinical features matter most"""
    # Sort by importance
    sorted_pairs = sorted(zip(feature_names, feature_values),
                          key=lambda x: abs(x[1]), reverse=True)
    names, values = zip(*sorted_pairs)

    colors = ['#d62728' if v > 0 else '#1f77b4' for v in values]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(names)), values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel('Feature Contribution to Risk Score', fontsize=12)
    ax.set_title(f'Risk Factors — Patient {patient_id}', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Feature chart saved to: {output_path}')

# ─── RISK TRAJECTORY PLOT ────────────────────────────────
def plot_risk_trajectory(patient_id, visit_dates, risk_scores, output_path):
    """Plots the patient's risk score over time with trend analysis"""
    fig, ax = plt.subplots(figsize=(12, 5))

    # Color zones
    ax.axhspan(0,  33, alpha=0.15, color='green',  label='Low Risk Zone')
    ax.axhspan(33, 66, alpha=0.15, color='orange', label='Medium Risk Zone')
    ax.axhspan(66, 100, alpha=0.15, color='red',   label='High Risk Zone')

    # Plot line
    ax.plot(visit_dates, risk_scores, 'o-', color='darkblue',
            linewidth=2.5, markersize=8, label='Risk Score')

    # Mark high-risk points
    for i, (d, s) in enumerate(zip(visit_dates, risk_scores)):
        if s > 66:
            ax.annotate(f'{s:.0f}', (d, s), textcoords='offset points',
                        xytext=(0, 10), color='red', fontweight='bold')

    ax.set_ylim(0, 100)
    ax.set_xlabel('Visit Date', fontsize=12)
    ax.set_ylabel('Cancer Risk Score', fontsize=12)
    ax.set_title(f'Risk Progression — Patient {patient_id}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Trajectory plot saved to: {output_path}')

# ─── CLINICAL REPORT GENERATOR ───────────────────────────
def generate_clinical_report(patient_data, risk_score, risk_category,
                              top_features, trajectory_summary, output_path):
    """Generates a structured text report for the doctor"""
    report_lines = [
        '=' * 60,
        '   MULTIMODAL BREAST CANCER RISK ASSESSMENT REPORT',
        '=' * 60,
        f"Patient ID      : {patient_data.get('id', 'N/A')}",
        f"Age             : {patient_data.get('age', 'N/A')}",
        f"Scan Date       : {patient_data.get('date', 'N/A')}",
        '-' * 60,
        'RISK ASSESSMENT',
        '-' * 60,
        f"Overall Risk Score  : {risk_score:.1f} / 100",
        f"Risk Category       : {risk_category}",
        '',
        'RISK FACTORS IDENTIFIED',
        '-' * 60,
    ]
    for feature, contribution in top_features:
        direction = 'increases' if contribution > 0 else 'decreases'
        report_lines.append(f"  {feature}: {direction} risk (impact: {abs(contribution):.2f})")

    report_lines += [
        '',
        'TEMPORAL ANALYSIS',
        '-' * 60,
        f"Risk Trend       : {trajectory_summary.get('risk_trend', 'N/A')}",
        f"Acceleration     : {trajectory_summary.get('acceleration_rate', 0):.2f} pts/visit",
        f"Anomaly Detected : {'YES' if trajectory_summary.get('is_anomalous') else 'NO'}",
        f"Warning          : {trajectory_summary.get('warning', '')}",
        '',
        'IMAGING ANALYSIS',
        '-' * 60,
        '  Heatmap generated — see attached image file',
        '  Red regions indicate tissue areas of interest',
        '',
        'RECOMMENDATION',
        '-' * 60,
    ]

    if risk_category == 'HIGH':
        report_lines.append('  URGENT: Immediate biopsy and specialist consultation recommended')
    elif risk_category == 'MEDIUM':
        report_lines.append('  FOLLOW-UP: Schedule imaging in 3 months. Monitor closely.')
    else:
        report_lines.append('  ROUTINE: Continue standard annual screening schedule')

    report_lines.append('=' * 60)

    report_text = '\n'.join(report_lines)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f'Clinical report saved to: {output_path}')
    return report_text

# ─── QUICK TEST ──────────────────────────────────────────
if __name__ == '__main__':
    print('Testing Module 5: Explainability')

    # Test risk trajectory plot
    mock_scores = [20, 25, 30, 42, 58, 72]
    mock_dates  = ['Jan', 'Mar', 'May', 'Jul', 'Sep', 'Nov']
    out_path = os.path.join(config.OUTPUT_DIR, 'test_trajectory.png')
    plot_risk_trajectory('TEST_001', mock_dates, mock_scores, out_path)

    # Test clinical report
    patient = {'id': 'TEST_001', 'age': 52, 'date': '2025-03-01'}
    top_feats = [('Family History', 0.35), ('Age', 0.28), ('Dense Tissue', 0.22)]
    traj = {'risk_trend': 'Rising', 'acceleration_rate': 10.4,
            'is_anomalous': True, 'warning': 'RAPID RISK ACCELERATION'}
    rpt_path = os.path.join(config.OUTPUT_DIR, 'test_report.txt')
    report = generate_clinical_report(patient, 72, 'HIGH', top_feats, traj, rpt_path)
    print(report)
    print('Module 5 working correctly!')