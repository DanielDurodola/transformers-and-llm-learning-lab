import torch
import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertModel

MODEL_NAME = "bert-base-uncased"

text = (
    "Quantum mechanics describes the behaviour of particles "
    "at microscopic scales."
)

# Load pretrained BERT tokenizer and model
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = BertModel.from_pretrained(
    MODEL_NAME,
    output_attentions=True
)

model.eval()

# Tokenize the input sentence
inputs = tokenizer(
    text,
    return_tensors="pt"
)

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0]
)

# Extract attention weights
with torch.no_grad():
    outputs = model(**inputs)

# Last Transformer layer: average attention across heads
last_layer_attention = outputs.attentions[-1][0]

average_attention = last_layer_attention.mean(dim=0)

attention_matrix = average_attention.numpy()

# Visualise attention weights
plt.figure(figsize=(10, 8))

plt.imshow(
    attention_matrix,
    cmap="viridis",
    interpolation="nearest"
)

plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
plt.yticks(range(len(tokens)), tokens)

plt.xlabel("Tokens receiving attention")
plt.ylabel("Tokens providing attention")
plt.title("BERT: Average Attention Across Heads (Final Layer)")

plt.colorbar(label="Attention weight")
plt.tight_layout()

plt.savefig("attention_heatmap.png", dpi=300)
plt.close()

print("Tokens:", tokens)
print("Attention matrix shape:", attention_matrix.shape)
print("Attention visualisation completed.")
