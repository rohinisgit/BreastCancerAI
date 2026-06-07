# module3_fusion_scoring.py
# Module 3: Multimodal Fusion and Risk Score Generation
# Uses Cross-Modal Attention + Transformer to fuse all modalities
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

# ─── CROSS-MODAL ATTENTION ───────────────────────────────
# This is the 'smart' part — it learns which modality matters
# more for each specific patient automatically
class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim=config.EMBED_DIM, num_heads=config.NUM_HEADS):
        super(CrossModalAttention, self).__init__()

        # Multi-head attention from PyTorch
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, key_value):
        # query: the feature we want to enhance
        # key_value: features it attends to
        q = query.unsqueeze(1)    # (batch, 1, embed_dim)
        kv = key_value.unsqueeze(1)
        attn_out, attn_weights = self.attention(q, kv, kv)
        out = self.norm(query + self.dropout(attn_out.squeeze(1)))
        return out, attn_weights

# ─── MULTIMODAL FUSION MODEL ─────────────────────────────
class MultimodalFusionModel(nn.Module):
    """
    Takes three feature vectors (image, clinical, temporal)
    Fuses them using cross-modal attention
    Outputs a risk score from 0 to 1 (multiply by 100 for percentage)
    """
    def __init__(self, embed_dim=config.EMBED_DIM, num_heads=config.NUM_HEADS):
        super(MultimodalFusionModel, self).__init__()

        # Cross-attention layers
        self.img_to_clin_attn  = CrossModalAttention(embed_dim, num_heads)
        self.img_to_temp_attn  = CrossModalAttention(embed_dim, num_heads)
        self.clin_to_img_attn  = CrossModalAttention(embed_dim, num_heads)

        # Transformer encoder to process the fused representation
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Fusion: concatenate all attended features → project
        self.fusion_layer = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU()
        )

        # Final risk score head
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim // 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Outputs value between 0 and 1
        )

    def forward(self, img_feat, clin_feat, temp_feat):
        # Cross-modal attention — each modality attends to others
        img_enhanced,  _ = self.img_to_clin_attn(img_feat, clin_feat)
        img_enhanced2, _ = self.img_to_temp_attn(img_enhanced, temp_feat)
        clin_enhanced, _ = self.clin_to_img_attn(clin_feat, img_feat)

        # Stack into sequence and run through transformer
        stacked = torch.stack([img_enhanced2, clin_enhanced, temp_feat], dim=1)
        transformed = self.transformer(stacked)

        # Concatenate all outputs
        fused = torch.cat([
            transformed[:, 0, :],  # image
            transformed[:, 1, :],  # clinical
            transformed[:, 2, :]   # temporal
        ], dim=1)

        # Fuse and predict risk
        fusion_out = self.fusion_layer(fused)
        risk_score = self.risk_head(fusion_out)  # (batch, 1) — value 0-1
        return risk_score * 100  # Scale to 0-100

# ─── RISK CLASSIFIER ─────────────────────────────────────
def classify_risk(score):
    """Converts a numeric risk score to a category"""
    score = float(score)
    if score <= config.LOW_RISK_MAX:
        return 'LOW', score
    elif score <= config.MED_RISK_MAX:
        return 'MEDIUM', score
    else:
        return 'HIGH', score

# ─── TRAINING FUNCTION ───────────────────────────────────
def train_fusion_model(model, optimizer, img_feat, clin_feat, temp_feat, labels):
    """One training step"""
    model.train()
    optimizer.zero_grad()
    risk_scores = model(img_feat, clin_feat, temp_feat)
    loss = nn.BCELoss()(risk_scores.squeeze() / 100, labels.float())
    loss.backward()
    optimizer.step()
    return loss.item()

# ─── QUICK TEST ──────────────────────────────────────────
if __name__ == '__main__':
    print('Testing Module 3: Fusion & Risk Scoring')
    model = MultimodalFusionModel().to(config.DEVICE)
    img_f  = torch.randn(2, 256).to(config.DEVICE)
    clin_f = torch.randn(2, 256).to(config.DEVICE)
    temp_f = torch.randn(2, 256).to(config.DEVICE)
    scores = model(img_f, clin_f, temp_f)
    print(f'Risk scores: {scores.detach().cpu().numpy().flatten()}')
    for s in scores.detach().cpu().numpy().flatten():
        cat, val = classify_risk(s)
        print(f'Score: {val:.1f} → Category: {cat}')
    print('Module 3 working correctly!')