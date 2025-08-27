import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name, device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def get_embedding_matrix(model):
    return model.transformer.wte.weight


def create_one_hot_and_embeddings(tokens, embed_weights, device):
    one_hot = torch.zeros((len(tokens), embed_weights.size(0)), device=device)
    one_hot[range(len(tokens)), tokens] = 1.0
    embeddings = one_hot @ embed_weights
    embeddings = embeddings.unsqueeze(0)
    return one_hot, embeddings
