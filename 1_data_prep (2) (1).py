import pandas as pd
from collections import Counter
import re

print("Loading data...")
df = pd.read_csv('dataset.csv')
df = df.dropna(subset=['text_', 'label'])
df['target'] = df['label'].apply(lambda x: 1 if x == 'CG' else 0)

# 1. Clean the text (lowercase, remove punctuation)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip().split() # Notice we SPLIT it into a list of words now!

print("Cleaning and splitting text...")
df['words'] = df['text_'].apply(clean_text)

# 2. Build the Vocabulary (The Dictionary)
print("Building vocabulary...")
all_words = []
for word_list in df['words']:
    all_words.extend(word_list)

# Count how many times each word appears
word_counts = Counter(all_words)

# Keep only the top 10,000 most common words to save memory
vocab_size = 10000
most_common_words = word_counts.most_common(vocab_size)

# Create a dictionary mapping each word to a unique number (starting at 1)
# We reserve 0 for "PADDING" (explained in the next step)
word_to_int = {word: i+1 for i, (word, count) in enumerate(most_common_words)}

# Add a special token for words that aren't in our top 10,000
word_to_int['<UNKNOWN>'] = len(word_to_int) + 1

print(f"Vocabulary built! 'the' is ID: {word_to_int.get('the')}")
print(f"Total unique words tracked: {len(word_to_int)}")