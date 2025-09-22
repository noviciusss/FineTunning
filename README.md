# FineTuning

This repository contains fine-tuned transformer models for various NLP tasks. Below are the models that have been trained and their respective details.

## 🤖 Fine-tuned Models

### 1. DistilBERT for AG News Classification
- **Model**: [noviciusss/agnewsDistilt](https://huggingface.co/noviciusss/agnewsDistilt)
- **Base Model**: DistilBERT Base Uncased
- **Dataset**: AG News (SetFit/ag_news)
- **Task**: News Article Classification
- **Classes**: 4 categories (World, Sports, Business, Sci/Tech)
- **Performance**: 
  - Accuracy: ~94.7%
  - F1 Macro: ~94.7%
- **Training Details**:
  - Epochs: 3
  - Learning Rate: 2e-5
  - Batch Size: 16 (train), 32 (eval)
  - Weight Decay: 0.01

### 2. RoBERTa for Banking Intent Classification
- **Model**: [noviciusss/RoBERTa-base_Banking77](https://huggingface.co/noviciusss/RoBERTa-base_Banking77)
- **Base Model**: FacebookAI/RoBERTa Base
- **Dataset**: Banking77 (mteb/banking77)
- **Task**: Banking Intent Classification
- **Classes**: 77 banking-related intents
- **Performance**:
  - Accuracy: ~93.7%
  - F1 Macro: ~93.6%
- **Training Details**:
  - Epochs: 5
  - Learning Rate: 2e-5
  - Batch Size: 16 (train), 32 (eval)
  - Weight Decay: 0.01

## 📊 Model Comparison

| Model | Dataset | Classes | Accuracy | F1 Macro | Base Model |
|-------|---------|---------|----------|----------|------------|
| agnewsDistilt | AG News | 4 | 94.7% | 94.7% | DistilBERT |
| RoBERTa-base_Banking77 | Banking77 | 77 | 93.7% | 93.6% | RoBERTa |

## 🚀 Usage

You can use these models directly from Hugging Face:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# For AG News Classification
tokenizer = AutoTokenizer.from_pretrained("noviciusss/agnewsDistilt")
model = AutoModelForSequenceClassification.from_pretrained("noviciusss/agnewsDistilt")

# For Banking Intent Classification
tokenizer = AutoTokenizer.from_pretrained("noviciusss/RoBERTa-base_Banking77")
model = AutoModelForSequenceClassification.from_pretrained("noviciusss/RoBERTa-base_Banking77")
```

## 📁 Repository Structure

```
FineTunning/
├── AgNews_DistilBERT_model/
│   └── FineTuning_1.ipynb          # DistilBERT fine-tuning notebook
├── RoBERTa_base_Banking77/
│   └── RoBERTa_base_Banking77.ipynb # RoBERTa fine-tuning notebook
└── README.md
```

## 🛠️ Training Environment

- **Framework**: Transformers (Hugging Face)
- **Hardware**: GPU-accelerated training
- **Evaluation Strategy**: Per epoch evaluation
- **Model Selection**: Best model based on accuracy

## 📝 Notes

- Both models use FP16 precision for efficient training
- Models are saved and pushed to Hugging Face Hub automatically
- Training includes comprehensive metrics tracking (accuracy, F1 macro)
- Data preprocessing includes proper tokenization and padding strategies
