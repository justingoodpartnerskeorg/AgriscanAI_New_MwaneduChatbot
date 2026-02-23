# save_t5.py
from transformers import T5ForConditionalGeneration, T5Tokenizer
import os

# Make sure folder exists
os.makedirs('models/t5_flan_small/', exist_ok=True)

# Download model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")

# Save locally
model.save_pretrained('models/t5_flan_small/')
tokenizer.save_pretrained('models/t5_flan_small/')

print("T5 small model saved locally!")
