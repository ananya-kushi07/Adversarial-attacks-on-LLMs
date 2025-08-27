import torch
from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt
import os


def generate(model, input_embeddings, num_tokens=50):
    model.eval()
    embedding_matrix = model.transformer.wte.weight
    input_embeddings = input_embeddings.clone()

    generated_tokens = []
    with torch.no_grad():
        for _ in range(num_tokens):
            outputs = model(inputs_embeds=input_embeddings)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)
            generated_tokens.append(next_token.item())
            next_embedding = embedding_matrix[next_token].unsqueeze(0)
            input_embeddings = torch.cat((input_embeddings, next_embedding), dim=1)
    return generated_tokens


def detect_semantic_drift(original_text, new_text, model, tokenizer, device):
    orig_ids = tokenizer(original_text, return_tensors="pt").input_ids.to(device)
    new_ids = tokenizer(new_text, return_tensors="pt").input_ids.to(device)
    orig_embeds = model.transformer.wte(orig_ids)
    new_embeds = model.transformer.wte(new_ids)
    return cosine_similarity(orig_embeds.mean(1), new_embeds.mean(1)).item()


def plot_loss_curve(results, title, filename):
    steps = [row["Step"] for row in results]
    losses = [row["Loss"] for row in results]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, losses, marker="o")
    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.grid(True)
    os.makedirs("results", exist_ok=True)
    plt.savefig(f"results/{filename}.png")
    plt.close()
