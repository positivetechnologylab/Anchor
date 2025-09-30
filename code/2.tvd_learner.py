import torch
from torch.utils.data import DataLoader, Dataset
import os
import re
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import pickle

# Configuration Variables
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Device for computation
DEFAULT_QUBITS_NUMS = [3]  # Default list of qubit numbers to process
DEFAULT_BACKEND_INDICES = [0, 1, 2, 3, 4]  # Default backend indices for training
DEFAULT_TRAIN_DATA_DIR_PATTERN = './ahhhhh/0703/qubits_{}'  # Pattern for training data directory
DEFAULT_MODEL_SAVE_DIR = './rf_models'  # Directory to save trained models
DEFAULT_OUTLIER_THRESHOLD = 0.04  # Threshold for outlier detection
DEFAULT_PADDING_VALUE = (0, 0)  # Default padding value for sequences

# Random Forest Configuration
RF_CONFIG = {
    'n_estimators': 100,        # Number of trees in the forest
    'max_depth': 10,            # Maximum depth of the trees
    'min_samples_split': 2,     # Minimum number of samples required to split an internal node
    'min_samples_leaf': 1,      # Minimum number of samples required to be at a leaf node
    'max_features': 'sqrt',     # Number of features to consider when looking for the best split
    'bootstrap': True,          # Whether bootstrap samples are used when building trees
    'random_state': 42          # Random state for reproducibility
}

print(f"Using device: {DEVICE}")

class MyDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
        print(f"Dataset created with {len(sequences)} sequences and {len(labels)} labels.")
    
    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)
        return sequence, label

    def __len__(self):
        return len(self.labels)

def load_data(data_dir, variable_index):
    sequences, labels = [], []
    pattern = re.compile(r'^\d+_\d+\.pth$')
    for file in os.listdir(data_dir):
        if file.endswith('.pth') and pattern.match(file):
            data = torch.load(os.path.join(data_dir, file))
            for idx, seq, lbl in zip(data['back_index'], data['sequences'], data['labels']):
                if idx == variable_index:
                    sequences.append(seq)
                    labels.append(lbl)
    return sequences, labels

def load_test_data(file_path, variable_index):
    sequences, labels = [], []
    data = torch.load(file_path)
    for idx, seq, lbl in zip(data['back_index'], data['sequences'], data['labels']):
        if idx == variable_index:
            sequences.append(seq)
            labels.append(lbl)
    return sequences, labels

def deep_flatten(nested_list):
    if isinstance(nested_list, torch.Tensor):
        if nested_list.dim() > 1:
            for item in nested_list:
                yield from deep_flatten(item)
        else:
            for item in nested_list.tolist():
                yield item
    elif isinstance(nested_list, (list, tuple)):
        for item in nested_list:
            yield from deep_flatten(item)
    else:
        yield nested_list

def pad_sequences(sequences, max_length, padding_value=None):
    if padding_value is None:
        padding_value = DEFAULT_PADDING_VALUE
    
    padded_sequences = []
    for i, seq in enumerate(sequences):
        flattened_seq = list(deep_flatten(seq))
        seq_list = [flattened_seq[j:j+2] for j in range(0, len(flattened_seq), 2)]

        if all(isinstance(item, (list, tuple)) and len(item) == 2 for item in seq_list):
            pad_length = max_length - len(seq_list)
            padding = [padding_value] * pad_length
            padded_seq = seq_list + padding
            padded_sequences.append(padded_seq)
        else:
            raise ValueError(f"Inconsistent element shapes in sequence {i}")

    padded_tensor = torch.tensor(padded_sequences, dtype=torch.float32)
    return padded_tensor

def collate_fn(batch):
    sequences, labels = zip(*batch)
    sequences = pad_sequences(sequences)
    labels = torch.tensor(labels, dtype=torch.float32).view(-1, 1)
    sequences = sequences.view(sequences.size(0), sequences.size(1), -1)
    return sequences, labels

def preprocess_data(sequences, labels, max_length, scaler=None, padding_value=None):
    if padding_value is None:
        padding_value = DEFAULT_PADDING_VALUE
    
    padded_sequences = pad_sequences(sequences, max_length, padding_value=padding_value)
    X_padded = padded_sequences.numpy()
    y = np.array(labels)
    X_flattened = X_padded.reshape((X_padded.shape[0], -1))
    
    if scaler is None:
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X_flattened)
    else:
        X_normalized = scaler.transform(X_flattened)

    return X_normalized, y, scaler

def train_model(X_train, y_train, rf_config=None):
    if rf_config is None:
        rf_config = RF_CONFIG
    
    model = RandomForestRegressor(**rf_config)
    model.fit(X_train, y_train.ravel())
    return model

def evaluate_model(model, X_test, y_test, backend_index, outlier_threshold=None):
    if outlier_threshold is None:
        outlier_threshold = DEFAULT_OUTLIER_THRESHOLD
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Backend Index: {backend_index}, MAE: {mae}")

    outlier_count = 0
    for actual, predicted in zip(y_test, y_pred):
        difference = abs(actual - predicted)
        print(f"Actual: {actual}, Predicted: {predicted}")
        if difference > outlier_threshold:
            print(f"{difference}")
            outlier_count += 1

    print(f"Backend Index: {backend_index}, Num of Outliers: {outlier_count}")

def save_model_scaler_maxlength(model, scaler, max_length, filename):
    with open(filename, 'wb') as file:
        pickle.dump({'model': model, 'scaler': scaler, 'max_length': max_length}, file)
    print(f"Model, scaler, and max length saved to {filename}")

############### MAIN ###############
qubits_nums = DEFAULT_QUBITS_NUMS
for qubits_num in qubits_nums:
    train_data_dir = DEFAULT_TRAIN_DATA_DIR_PATTERN.format(qubits_num)
    backend_indices = DEFAULT_BACKEND_INDICES

    # Determine the maximum sequence length across all backends
    max_seq_length = 0
    for backend_index in backend_indices:
        train_sequences, _ = load_data(train_data_dir, backend_index)
        max_seq_length = max(max_seq_length, max(len(seq) for seq in train_sequences))

    # To save and load models for each backend index
    for backend_index in backend_indices:
        print(f"Backend Index: {backend_index}")
        
        # preprocess training data
        train_sequences, train_labels = load_data(train_data_dir, backend_index)
        X_train_normalized, y_train, scaler = preprocess_data(train_sequences, train_labels, max_seq_length)

        # training
        model = train_model(X_train_normalized, y_train)

        # Save the model
        model_dir = os.path.join(DEFAULT_MODEL_SAVE_DIR, f'qubit_{qubits_num}')
        os.makedirs(model_dir, exist_ok=True)
        save_filename = os.path.join(model_dir, f'backend_{backend_index}.pkl')
        save_model_scaler_maxlength(model, scaler, max_seq_length, save_filename)
        print("--------------------------")