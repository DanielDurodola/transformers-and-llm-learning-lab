Transformer Attention Visualisation

Overview

This experiment explores how a pretrained BERT Transformer model distributes attention across tokens in a scientific sentence.

The objective is to extract attention weights from the final Transformer layer and visualise the relationships between tokens using a heatmap.

Methodology

* Model: BERT (bert-base-uncased)
* Framework: PyTorch and Hugging Face Transformers
* Input: A scientific sentence concerning quantum mechanics
* Attention extraction: Final Transformer layer
* Aggregation: Average attention weights across all attention heads
* Visualisation: Matplotlib heatmap

Output

The experiment generates:

* attention_heatmap.png — visual representation of token-to-token attention weights.

Scientific Interpretation

The heatmap illustrates how attention is distributed between tokens during the model’s processing of the input sentence.

Brighter regions indicate relatively higher attention weights, while darker regions indicate lower weights.

Attention weights provide insight into the model’s internal computations, but they should not automatically be interpreted as complete or faithful explanations of the model’s reasoning.

Reproducibility

The experiment uses a publicly available pretrained BERT model and can be reproduced using the accompanying Python script.

Limitations

This is an exploratory demonstration using one sentence and one pretrained model. The results are not intended to establish general conclusions about language understanding or Transformer performance.

Author

Durodola Daniel
Physics Undergraduate | Computational Physics and Machine Learning
