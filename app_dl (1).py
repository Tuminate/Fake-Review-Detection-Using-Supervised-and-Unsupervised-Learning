import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import joblib
import re

st.set_page_config(page_title="Deep Learning Review AI", page_icon="🧠", layout="wide")
st.title("🧠 Deep Learning Fake Review Detector")
st.markdown("Comparing **Supervised LSTM** vs **Semi-Supervised LSTM** (PyTorch)")

# Recreate the model structure so PyTorch knows how to load the weights
class ReviewLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(ReviewLSTM, self).__init__()
        # 1. Embedding Layer: Translates Word IDs to Math Vectors
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 2. UPGRADE: Bi-directional LSTM
        # bidirectional=True means it reads left-to-right AND right-to-left
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        # 3. UPGRADE: Dropout Layer
        # Randomly turns off 50% of neurons to prevent memorization (overfitting)
        self.dropout = nn.Dropout(0.5)
        
        # 4. UPGRADE: Linear Layer size doubled
        # Because the LSTM read in two directions, it outputs twice as much information,
        # so our final layer must be hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
        # 5. Sigmoid: Squeezes output between 0 and 1
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        
        # Grab the context after reading the whole sequence
        out = lstm_out[:, -1, :] 
        
        # Apply the Dropout blindfold before making the final decision
        out = self.dropout(out)
        out = self.fc(out)
        return self.sigmoid(out).squeeze()

# Load everything into memory
@st.cache_resource
def load_pytorch_models():
    try:
        vocab_to_int = joblib.load('vocab.pkl')
        vocab_size = len(vocab_to_int) + 2
        
        # Initialize bare models
        sup_model = ReviewLSTM(vocab_size, 64, 128)
        semi_model = ReviewLSTM(vocab_size, 64, 128)
        
        # Load the trained weights
        sup_model.load_state_dict(torch.load('sup_lstm.pt', map_location=torch.device('cpu')))
        semi_model.load_state_dict(torch.load('semi_lstm.pt', map_location=torch.device('cpu')))
        
        sup_model.eval()
        semi_model.eval()
        
        return vocab_to_int, sup_model, semi_model
    except FileNotFoundError:
        return None, None, None

vocab_to_int, supervised_net, semi_net = load_pytorch_models()

def preprocess_text(text, vocab_to_int, seq_length=100):
    # Clean text
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.strip().split()
    
    # Convert to Integers
    ints = [vocab_to_int.get(w, vocab_to_int['<UNKNOWN>']) for w in words]
    
    # Pad to exact length of 100
    features = np.zeros(seq_length, dtype=int)
    features[-len(ints):] = np.array(ints)[:seq_length]
    
    # Convert to PyTorch Tensor (batch size of 1)
    return torch.from_numpy(features).unsqueeze(0)

if supervised_net is None:
    st.error("⚠️ PyTorch models not found! Please run `python train_dl.py` in your terminal.")
else:
    user_review = st.text_area("Paste a review to pass through the Neural Networks:", height=150)
    
    if st.button("Run Neural Networks", type="primary"):
        if user_review.strip() == "":
            st.warning("Please enter a review.")
        else:
            with st.spinner('Propagating through LSTM cells...'):
                # Prep text
                input_tensor = preprocess_text(user_review, vocab_to_int)
                
                # Predict
                with torch.no_grad():
                    sup_prob = supervised_net(input_tensor).item()
                    semi_prob = semi_net(input_tensor).item()
                
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Supervised LSTM")
                st.caption("Trained on 20% labeled data")
                if sup_prob > 0.5:
                    st.error(f"🚨 **FAKE** (Confidence: {sup_prob*100:.2f}%)")
                else:
                    st.success(f"✅ **GENUINE** (Confidence: {(1-sup_prob)*100:.2f}%)")
                    
            with col2:
                st.subheader("🧠 Semi-Supervised LSTM")
                st.caption("Trained with Pseudo-labeling (100% data)")
                if semi_prob > 0.5:
                    st.error(f"🚨 **FAKE** (Confidence: {semi_prob*100:.2f}%)")
                else:
                    st.success(f"✅ **GENUINE** (Confidence: {(1-semi_prob)*100:.2f}%)")