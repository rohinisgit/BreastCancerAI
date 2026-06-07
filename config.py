# config.py — Central configuration for the entire project
# This file stores all paths, settings, and hyperparameters

import os

# ─── BASE PATHS ─────────────────────────────────────────
BASE_DIR    = r'F:\BreastCancerAI'          # Your project folder
DATA_DIR    = os.path.join(BASE_DIR, 'data')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR  = os.path.join(BASE_DIR, 'outputs')
LOG_DIR     = os.path.join(BASE_DIR, 'logs')

# ─── DATASET PATHS ─────────────────────────────────────
MAMMO_DIR   = os.path.join(DATA_DIR, 'mammography')
ULTRA_DIR   = os.path.join(DATA_DIR, 'ultrasound')
THERMO_DIR  = os.path.join(DATA_DIR, 'thermography')
CLINICAL_DIR= os.path.join(DATA_DIR, 'clinical')

# ─── IMAGE SETTINGS ─────────────────────────────────────
IMG_SIZE    = 224       # Image will be resized to 224x224 pixels
BATCH_SIZE  = 16        # How many images to process at once
NUM_WORKERS = 2         # Parallel workers for loading data

# ─── TRAINING SETTINGS ──────────────────────────────────
LEARNING_RATE = 0.0001  # How fast the model learns
NUM_EPOCHS    = 20      # How many full passes through data
TRAIN_SPLIT   = 0.7     # 70% data for training
VAL_SPLIT     = 0.15    # 15% for validation
TEST_SPLIT    = 0.15    # 15% for final testing

# ─── MODEL SETTINGS ─────────────────────────────────────
IMAGE_MODEL   = 'efficientnet_b4'  # CNN for images
EMBED_DIM     = 256    # Embedding dimension for fusion
NUM_HEADS     = 8      # Transformer attention heads
DROPOUT       = 0.3    # Dropout rate for regularization

# ─── RISK SCORE THRESHOLDS ──────────────────────────────
LOW_RISK_MAX  = 33     # 0-33  = Low risk
MED_RISK_MAX  = 66     # 34-66 = Medium risk
HIGH_RISK_MIN = 67     # 67-100= High risk

# ─── DEVICE SETTINGS ────────────────────────────────────
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {DEVICE}')

# ─── CREATE DIRECTORIES IF THEY DON'T EXIST ─────────────
for directory in [MODEL_DIR, OUTPUT_DIR, LOG_DIR]:
    os.makedirs(directory, exist_ok=True)