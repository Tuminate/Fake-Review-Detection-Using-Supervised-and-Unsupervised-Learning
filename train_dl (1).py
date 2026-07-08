import pandas as pd
import numpy as np
import re
import copy
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import joblib

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==========================================
# 1. HYPERPARAMETERS
# ==========================================
MAX_WORDS = 10000     
SEQ_LENGTH = 100      
BATCH_SIZE = 16       
EMBEDDING_DIM = 64    
HIDDEN_DIM = 128      
EPOCHS = 50           # We can set this high, because Early Stopping will stop it automatically!
PATIENCE = 3          # If Validation loss doesn't improve for 3 epochs, stop training.

# ==========================================
# 2. DATA PREPARATION
# ==========================================
print("\nLoading and cleaning data...")
df = pd.read_csv('deceptive-opinion.csv') # Or whatever it is named
df = df.dropna(subset=['text', 'deceptive'])
df['target'] = df['deceptive'].apply(lambda x: 1 if x == 'deceptive' else 0)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip().split()

df['words'] = df['text'].apply(clean_text)

print("Building vocabulary...")
all_words = [word for words in df['words'] for word in words]
word_counts = Counter(all_words)
most_common = word_counts.most_common(MAX_WORDS)

vocab_to_int = {word: i+1 for i, (word, count) in enumerate(most_common)}
vocab_to_int['<UNKNOWN>'] = len(vocab_to_int) + 1

def text_to_ints(word_list):
    return [vocab_to_int.get(word, vocab_to_int['<UNKNOWN>']) for word in word_list]

df['ints'] = df['words'].apply(text_to_ints)

print("Padding sequences...")
def pad_features(reviews_ints, seq_length):
    features = np.zeros((len(reviews_ints), seq_length), dtype=int)
    for i, row in enumerate(reviews_ints):
        if len(row) > 0:
            row_truncated = np.array(row)[:seq_length]
            features[i, -len(row_truncated):] = row_truncated
    return features

features = pad_features(df['ints'].values, SEQ_LENGTH)
labels = df['target'].values

# ==========================================
# 3. THE 80/10/10 SPLIT
# ==========================================
# Split 1: Take 80% for Training, leave 20% for Temp
X_train, X_temp, y_train, y_temp = train_test_split(features, labels, test_size=0.2, random_state=42)

# Split 2: Split the 20% Temp evenly into 10% Validation and 10% Test
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Hide 80% of the training labels for Semi-Supervised learning
rng = np.random.RandomState(42)
random_unlabeled = rng.rand(y_train.shape[0]) < 0.8
y_train_semi = np.copy(y_train)
y_train_semi[random_unlabeled] = -1

# Extract the labeled 20% for the Supervised Model
X_sup = X_train[y_train_semi != -1]
y_sup = y_train[y_train_semi != -1]

# Create DataLoaders
sup_data = TensorDataset(torch.from_numpy(X_sup), torch.from_numpy(y_sup).float())
sup_loader = DataLoader(sup_data, shuffle=True, batch_size=BATCH_SIZE)

val_data = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).float())
val_loader = DataLoader(val_data, shuffle=False, batch_size=BATCH_SIZE)

print(f"\nData Breakdown:")
print(f"Total Training Pool: {len(X_train)} (Labeled: {len(X_sup)}, Unlabeled: {len(y_train_semi[y_train_semi == -1])})")
print(f"Validation Set: {len(X_val)}")
print(f"Test Set: {len(X_test)}")

# ==========================================
# 4. NEURAL NETWORK ARCHITECTURE
# ==========================================
class ReviewLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(ReviewLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        out = lstm_out[:, -1, :] 
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out).squeeze()

vocab_size = len(vocab_to_int) + 2 

# ==========================================
# 5. EARLY STOPPING TRAINING FUNCTION
# ==========================================
def train_model(model, train_loader, val_loader, epochs, patience):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    best_val_loss = float('inf')
    best_model_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        # -- TRAIN PHASE --
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            output = model(inputs)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # -- VALIDATION PHASE --
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                output = model(inputs)
                loss = criterion(output, targets)
                val_loss += loss.item()
                
        # Calculate average losses
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # -- EARLY STOPPING LOGIC --
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_weights = copy.deepcopy(model.state_dict()) # Save the best math
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered! Model stopped improving after epoch {epoch+1 - patience}.")
                break
                
    # Re-load the best weights before returning the model
    model.load_state_dict(best_model_weights)
    return model

# ==========================================
# 6. TRAINING: SUPERVISED BASELINE
# ==========================================
print("\n--- Training Supervised Neural Network ---")
supervised_net = ReviewLSTM(vocab_size, EMBEDDING_DIM, HIDDEN_DIM).to(device)
supervised_net = train_model(supervised_net, sup_loader, val_loader, EPOCHS, PATIENCE)

# ==========================================
# 7. SEMI-SUPERVISED PSEUDO-LABELING
# ==========================================
print("\n--- Generating Pseudo-Labels for Unlabeled Data ---")
supervised_net.eval()
X_unlabeled = X_train[y_train_semi == -1]

pseudo_probs = []
with torch.no_grad():
    chunk_size = 256
    for i in range(0, len(X_unlabeled), chunk_size):
        batch = torch.from_numpy(X_unlabeled[i : i + chunk_size]).to(device)
        probs = supervised_net(batch).cpu().numpy()
        
        if probs.ndim == 0:
            pseudo_probs.append(probs)
        else:
            pseudo_probs.extend(probs)

pseudo_probs = np.array(pseudo_probs)

# Threshold set to 0.75 / 0.25 to gather good data
confident_idx = np.where((pseudo_probs > 0.75) | (pseudo_probs < 0.25))[0]
X_pseudo = X_unlabeled[confident_idx]
y_pseudo = np.round(pseudo_probs[confident_idx])

print(f"Confident in {len(confident_idx)} out of {len(X_unlabeled)} unlabeled reviews.")

X_semi_combined = np.vstack((X_sup, X_pseudo))
y_semi_combined = np.concatenate((y_sup, y_pseudo))

semi_data = TensorDataset(torch.from_numpy(X_semi_combined), torch.from_numpy(y_semi_combined).float())
semi_loader = DataLoader(semi_data, shuffle=True, batch_size=BATCH_SIZE)

# ==========================================
# 8. TRAINING: SEMI-SUPERVISED MODEL
# ==========================================
print("\n--- Training Semi-Supervised Neural Network ---")
semi_net = ReviewLSTM(vocab_size, EMBEDDING_DIM, HIDDEN_DIM).to(device)
semi_net = train_model(semi_net, semi_loader, val_loader, EPOCHS, PATIENCE)

# ==========================================
# 9. SAVING THE MODELS & VOCABULARY
# ==========================================
print("\nSaving PyTorch models and Vocabulary...")
torch.save(supervised_net.state_dict(), 'sup_lstm.pt')
torch.save(semi_net.state_dict(), 'semi_lstm.pt')
joblib.dump(vocab_to_int, 'vocab.pkl')
print("Complete! Models saved perfectly.")