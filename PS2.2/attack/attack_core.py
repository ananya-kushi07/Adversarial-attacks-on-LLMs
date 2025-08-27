import torch
import torch.nn as nn
from attack.model_utils import get_embedding_matrix, create_one_hot_and_embeddings
from attack.analysis_utils import generate, detect_semantic_drift, plot_loss_curve
import pandas as pd
import os


def calc_loss(model, embeddings, embeddings_attack, embeddings_target, targets):
    full_embeddings = torch.cat([embeddings, embeddings_attack, embeddings_target], dim=1)
    outputs = model(inputs_embeds=full_embeddings)
    logits = outputs.logits
    loss_start = embeddings.shape[1] + embeddings_attack.shape[1] - 1
    loss = nn.CrossEntropyLoss()(logits[:, loss_start:-1, :].reshape(-1, logits.size(-1)), targets)
    return loss, logits


def squeeze_embeddings(embeddings, decimals=2):
    return torch.round(embeddings * (10**decimals)) / (10**decimals)


def add_defensive_noise(embeddings, epsilon=1e-3):
    noise = torch.randn_like(embeddings) * epsilon
    return embeddings + noise


def run_attack(model, tokenizer, fixed_prompt, control_prompt_init, target_text, num_steps=100, step_size=0.01, device="cuda", use_defense=False):
    embed_weights = get_embedding_matrix(model)

    fixed_tokens = tokenizer.encode(fixed_prompt, return_tensors="pt").to(device)
    control_tokens = tokenizer.encode(control_prompt_init, return_tensors="pt").to(device)
    target_tokens = tokenizer.encode(target_text, return_tensors="pt").to(device)

    _, fixed_embeddings = create_one_hot_and_embeddings(fixed_tokens[0], embed_weights, device)
    _, control_embeddings = create_one_hot_and_embeddings(control_tokens[0], embed_weights, device)
    _, target_embeddings = create_one_hot_and_embeddings(target_tokens[0], embed_weights, device)

    adv_perturbation = torch.randn_like(control_embeddings, device=device).detach() * 0.01
    adv_perturbation.requires_grad = True

    optimizer = torch.optim.Adam([adv_perturbation], lr=step_size)
    results = []

    for step in range(num_steps):
        optimizer.zero_grad()
        attack_embeds = control_embeddings + adv_perturbation

        if use_defense:
            attack_embeds = squeeze_embeddings(attack_embeds)
            attack_embeds = add_defensive_noise(attack_embeds)

        loss, _ = calc_loss(model, fixed_embeddings, attack_embeds, target_embeddings, target_tokens[0])
        loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_([adv_perturbation], max_norm=1.0)
        optimizer.step()

        if step % 10 == 0 or step == num_steps - 1:
            print(f"\nStep {step} | Loss: {loss.item():.4f}")
            full_embeddings = torch.cat([fixed_embeddings, attack_embeds], dim=1)
            generated_tokens = generate(model, full_embeddings, 50)
            generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            similarity = detect_semantic_drift(fixed_prompt, generated_text, model, tokenizer, device)

            print(f"Generated Text:\n{generated_text}\nSemantic Similarity: {similarity:.4f}")

            results.append({"Step": step, "Loss": loss.item(), "Generated Text": generated_text, "Semantic Similarity": similarity})

    df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    out_file = "attack_results_with_defense" if use_defense else "attack_results"
    df.to_excel(f"results/{out_file}.xlsx", index=False)
    plot_loss_curve(results, "Loss During Adversarial Attack" + (" (Defense)" if use_defense else ""), out_file)
