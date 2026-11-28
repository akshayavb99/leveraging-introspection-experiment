# Import libraries

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()  # Reads variables from .env into os.environ

token = os.getenv("HF_TOKEN")
if not token:
    raise ValueError("HF_TOKEN is missing from .env or environment variables.")

login(token=token)

# Define model you want to use

model_id = "meta-llama/Llama-3.1-8B-Instruct"

# Initialize the tokenizer and the model

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

print("Loaded model on:", model.device)