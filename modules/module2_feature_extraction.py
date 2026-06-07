# module2_feature_extraction.py
# Module 2: Deep Learning Feature Extraction
# Builds: Image CNN, Clinical MLP, Temporal BiLSTM
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import timm  # timm gives us EfficientNet and other pre-trained models
import config

# ─── MODEL 1: IMAGE FEATURE EXTRACTOR ────────────────────
# Uses EfficientNet-B4 pre-trained on ImageNet
# Detects micro-calcifications, tissue density, asymmetry
class ImageFeatureExtractor(nn.Module):
    def __init__(self, embed_dim=config.EMBED_DIM):
        super(ImageFeatureExtractor, self).__init__()

        # Load EfficientNet-B4 with pre-trained ImageNet weights
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=True,
            num_classes=0  # Remove final classification layer
        )

        # Get the feature size from EfficientNet
        backbone_out = self.backbone.num_features  # 1792 for efficientnet_b4

        # Project to our embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(backbone_out, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )

    def forward(self, x):
        # x shape: (batch_size, 3, 224, 224)
        features = self.backbone(x)          # (batch, 1792)
        embedding = self.projection(features) # (batch, embed_dim)
        return embedding

# ─── MODEL 2: CLINICAL FEATURE ENCODER ───────────────────
# Takes structured patient data (age, history, hormones)
# Encodes into same embedding space as image features
class ClinicalFeatureEncoder(nn.Module):
    def __init__(self, input_dim=10, embed_dim=config.EMBED_DIM):
        super(ClinicalFeatureEncoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        # x shape: (batch_size, input_dim)
        return self.encoder(x)  # (batch_size, embed_dim)

# ─── MODEL 3: TEMPORAL SIGNAL ENCODER (BiLSTM) ───────────
# Processes time-series physiological signals from wearables
# BiLSTM reads signals FORWARD and BACKWARD for better context
class TemporalSignalEncoder(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, embed_dim=config.EMBED_DIM,
                 num_layers=2):
        super(TemporalSignalEncoder, self).__init__()

        # Bidirectional LSTM — reads sequence in both directions
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,  # This makes it Bi-directional
            dropout=0.2
        )

        # Project BiLSTM output to embedding dimension
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        lstm_out, (h_n, c_n) = self.bilstm(x)
        # Take the last hidden state from both directions
        last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        embedding = self.projection(last_hidden)
        return embedding  # (batch_size, embed_dim)

# ─── COMBINED EXTRACTOR ──────────────────────────────────
class FeatureExtractorBundle:
    """Bundles all three extractors together for easy use"""
    def __init__(self, clinical_input_dim=10):
        self.image_extractor    = ImageFeatureExtractor().to(config.DEVICE)
        self.clinical_extractor = ClinicalFeatureEncoder(input_dim=clinical_input_dim).to(config.DEVICE)
        self.temporal_extractor = TemporalSignalEncoder().to(config.DEVICE)

    def extract_image_features(self, images):
        return self.image_extractor(images)

    def extract_clinical_features(self, clinical_data):
        return self.clinical_extractor(clinical_data)

    def extract_temporal_features(self, signals):
        return self.temporal_extractor(signals)

if __name__ == '__main__':
    print('Testing Module 2: Feature Extraction')
    print(f'Device: {config.DEVICE}')

    # Test image model with dummy data
    dummy_images = torch.randn(2, 3, 224, 224).to(config.DEVICE)
    img_model = ImageFeatureExtractor().to(config.DEVICE)
    img_features = img_model(dummy_images)
    print(f'Image features shape: {img_features.shape}')

    # Test clinical model with dummy data
    dummy_clinical = torch.randn(2, 10).to(config.DEVICE)
    clin_model = ClinicalFeatureEncoder(input_dim=10).to(config.DEVICE)
    clin_features = clin_model(dummy_clinical)
    print(f'Clinical features shape: {clin_features.shape}')
    # Test temporal model with dummy data
    dummy_signals = torch.randn(2, 24, 1).to(config.DEVICE)
    temp_model = TemporalSignalEncoder().to(config.DEVICE)
    temp_features = temp_model(dummy_signals)
    print(f'Temporal features shape: {temp_features.shape}')

    print('Module 2 working correctly!')