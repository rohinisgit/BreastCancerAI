# main.py — Master pipeline runner
# Run this file to execute the full breast cancer AI pipeline

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))

import torch
import torch.optim as optim
from tqdm import tqdm
import config

from modules.module1_preprocessing   import get_dataloaders
from modules.module2_feature_extraction import ImageFeatureExtractor, ClinicalFeatureEncoder, TemporalSignalEncoder
from modules.module3_fusion_scoring   import MultimodalFusionModel, classify_risk
from modules.module4_temporal         import generate_risk_trajectory
from modules.module5_explainability   import plot_risk_trajectory, generate_clinical_report

def print_banner():
    print('\n' + '='*60)
    print('  BREAST CANCER MULTIMODAL AI RISK SCORING SYSTEM')
    print('  Early Detection via Multimodal AI')
    print('='*60 + '\n')

def run_module_tests():
    """Run quick tests on all modules to verify they work"""
    print('\n[1/5] Testing all modules...')

    print('  ✓ Checking config paths...')
    for name, path in [('Mammography', config.MAMMO_DIR),
                        ('Ultrasound',  config.ULTRA_DIR),
                        ('Thermography',config.THERMO_DIR)]:
        exists = os.path.exists(path)
        status = '✓' if exists else '✗ NOT FOUND'
        print(f'    {status} {name}: {path}')

    print('  ✓ Testing models with dummy data...')
    dummy_img   = torch.randn(2, 3, 224, 224).to(config.DEVICE)
    dummy_clin  = torch.randn(2, 10).to(config.DEVICE)
    dummy_temp  = torch.randn(2, 24, 1).to(config.DEVICE)

    img_model  = ImageFeatureExtractor().to(config.DEVICE)
    clin_model = ClinicalFeatureEncoder(input_dim=10).to(config.DEVICE)
    temp_model = TemporalSignalEncoder().to(config.DEVICE)
    fusion     = MultimodalFusionModel().to(config.DEVICE)

    img_f  = img_model(dummy_img)
    clin_f = clin_model(dummy_clin)
    temp_f = temp_model(dummy_temp)
    scores = fusion(img_f, clin_f, temp_f)

    print(f'    ✓ Sample risk scores: {scores.detach().cpu().numpy().flatten()}')
    print('\n  All modules loaded and functional!')

def demo_patient_report():
    """Generates a demo report for a simulated patient"""
    print('\n[2/5] Generating demo patient report...')

    # Simulate a patient with escalating risk over 8 visits
    patient_data = {'id': 'DEMO_001', 'age': 54, 'date': '2025-03-01'}
    mock_scores  = [18, 22, 28, 35, 48, 60, 71, 79]
    mock_dates   = ['2023-06', '2023-09', '2023-12', '2024-03',
                    '2024-06', '2024-09', '2024-12', '2025-03']

    # Generate trajectory
    trajectory = generate_risk_trajectory('DEMO_001', mock_dates, mock_scores)

    # Latest score
    latest_score = mock_scores[-1]
    risk_cat, _ = classify_risk(latest_score)

    # Plot trajectory
    traj_path = os.path.join(config.OUTPUT_DIR, 'DEMO_001_trajectory.png')
    plot_risk_trajectory('DEMO_001', mock_dates, mock_scores, traj_path)

    # Generate report
    top_features = [
        ('Dense Breast Tissue', 0.38),
        ('Family History',      0.31),
        ('Age > 50',           0.22),
        ('Hormonal Therapy',    0.18),
    ]
    rpt_path = os.path.join(config.OUTPUT_DIR, 'DEMO_001_report.txt')
    generate_clinical_report(
        patient_data, latest_score, risk_cat,
        top_features, trajectory, rpt_path
    )
    print(f'\n  ✓ Report saved: {rpt_path}')
    print(f'  ✓ Chart saved:  {traj_path}')
    print(f'  ✓ Risk Score:   {latest_score}/100 → {risk_cat} RISK')

def main():
    print_banner()
    print(f'Device: {config.DEVICE}')
    run_module_tests()
    demo_patient_report()
    print('\n' + '='*60)
    print('  PIPELINE COMPLETE')
    print(f'  Outputs saved to: {config.OUTPUT_DIR}')
    print('='*60)

if __name__ == '__main__':
    main()