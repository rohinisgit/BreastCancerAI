# module1_preprocessing.py
# Module 1: Data Loading and Preprocessing
# Handles: Images (mammography, ultrasound, thermography) + Clinical CSV
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, cv2, torch, numpy as np, pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from PIL import Image
import config

# ─── STEP 1: IMAGE PREPROCESSING TRANSFORMS ─────────────
# These operations are applied to every image before it enters the model
train_transforms = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),   # Augmentation: random flip
    transforms.RandomRotation(degrees=15),    # Augmentation: slight rotation
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Brightness variation
    transforms.ToTensor(),                    # Convert image to tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])  # ImageNet normalization
])

val_transforms = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ─── STEP 2: CUSTOM DATASET CLASS ────────────────────────
class BreastCancerDataset(Dataset):
    """
    Custom dataset that loads images and their labels.
    label: 0 = benign/normal, 1 = malignant/cancerous
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image    = Image.open(img_path).convert('RGB')
        label    = torch.tensor(self.labels[idx], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, label

# ─── STEP 3: LOAD IMAGES FROM FOLDER ─────────────────────
def load_image_paths_and_labels(data_dir):
    """
    Walks through the data folder.
    Expects structure: data_dir/benign/*.jpg and data_dir/malignant/*.jpg
    Returns list of paths and list of labels (0 or 1)
    """
    image_paths, labels = [], []
    label_map = {'benign': 0, 'normal': 0, 'malignant': 1, 'cancer': 1}

    for folder_name in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        label = label_map.get(folder_name.lower(), -1)
        if label == -1:
            print(f'Warning: Unknown folder name: {folder_name}. Skipping.')
            continue
        for fname in os.listdir(folder_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(os.path.join(folder_path, fname))
                labels.append(label)

    print(f'Total images found: {len(image_paths)}')
    print(f'Malignant: {sum(labels)}, Benign: {len(labels)-sum(labels)}')
    return image_paths, labels

# ─── STEP 4: SPLIT DATA INTO TRAIN/VAL/TEST ──────────────
def split_data(image_paths, labels):
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels,
        test_size=(1 - config.TRAIN_SPLIT),
        stratify=labels, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        stratify=y_temp, random_state=42
    )
    print(f'Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}')
    return X_train, X_val, X_test, y_train, y_val, y_test

# ─── STEP 5: CREATE DATALOADERS ──────────────────────────
def get_dataloaders(data_dir):
    paths, labels = load_image_paths_and_labels(data_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(paths, labels)

    train_ds = BreastCancerDataset(X_train, y_train, transform=train_transforms)
    val_ds   = BreastCancerDataset(X_val,   y_val,   transform=val_transforms)
    test_ds  = BreastCancerDataset(X_test,  y_test,  transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader

# ─── STEP 6: CLINICAL DATA PREPROCESSING ─────────────────
def preprocess_clinical_data(csv_path):
    """
    Loads patient clinical CSV data.
    Expected columns: age, family_history, hormonal_therapy, biopsy_history, label
    """
    df = pd.read_csv(csv_path)
    print(f'Clinical data shape: {df.shape}')
    print(f'Columns: {list(df.columns)}')

    # Separate features and label
    label_col = 'label' if 'label' in df.columns else df.columns[-1]
    y = df[label_col].values
    X = df.drop(columns=[label_col])

    # Handle missing values with KNN imputation
    imputer = KNNImputer(n_neighbors=5)
    X_imputed = imputer.fit_transform(X)

    # Normalize all features to 0-1 range
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    print(f'Clinical features ready. Shape: {X_scaled.shape}')
    return X_scaled, y, scaler

# ─── QUICK TEST ──────────────────────────────────────────
if __name__ == '__main__':
    print('Testing Module 1: Preprocessing')
    print(f'Mammography path: {config.MAMMO_DIR}')
    print(f'Path exists: {os.path.exists(config.MAMMO_DIR)}')
    print('Module 1 loaded successfully!')