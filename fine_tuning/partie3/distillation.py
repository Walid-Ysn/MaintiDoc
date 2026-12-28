"""Partie 3 — Distillation de connaissances (professeur -> élève).

Démonstration réelle, exécutable sur CPU, des trois types de distillation :

1. Réponses : le professeur génère des réponses ; l'élève apprend à les imiter (SFT + LoRA).
2. Distributions : l'élève s'aligne sur la loi de probabilité complète du professeur
   (divergence KL, température T, réduction de la température).
3. Représentations : l'élève s'aligne sur les états cachés intermédiaires du professeur
   (une projection linéaire relie la dimension élève à la dimension professeur, perte MSE).

Couple de démonstration sur CPU (réduit par rapport à l'énoncé 72B -> 3B) :
professeur Qwen/Qwen2.5-1.5B-Instruct, élève Qwen/Qwen2.5-0.5B-Instruct (même tokenizer).
Modèles configurables par variables d'environnement PARTIE3_TEACHER / PARTIE3_STUDENT.

Usage : python fine_tuning/partie3/distillation.py
Sortie : outputs/partie3_distillation.json
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
SORTIE = ROOT / "outputs" / "partie3_distillation.json"

TEACHER = os.getenv("PARTIE3_TEACHER", "Qwen/Qwen2.5-1.5B-Instruct")
STUDENT = os.getenv("PARTIE3_STUDENT", "Qwen/Qwen2.5-0.5B-Instruct")

# float32 : sur CPU, bfloat16 est émulé et beaucoup plus lent.
DTYPE = torch.float32
TEMPERATURE = 2.0
STEPS = int(os.getenv("PARTIE3_STEPS", "4"))
NB_TRAIN = int(os.getenv("PARTIE3_NB_TRAIN", "4"))
NB_EVAL = int(os.getenv("PARTIE3_NB_EVAL", "2"))

PROMPTS_TRAIN = [
    "Que vérifier en premier si une pompe ne démarre pas ?",
    "Comment vérifier un extincteur ?",
    "Que faire si le disjoncteur d'une armoire électrique déclenche ?",
    "Comment signaler une fuite d'eau dans un local technique ?",
    "Pourquoi un climatiseur ne refroidit plus ?",
    "Quels contrôles faire avant d'intervenir sur un convoyeur ?",
    "Que signifie un code défaut de surchauffe moteur ?",
    "Comment consigner un équipement avant une intervention ?",
]
PROMPTS_EVAL = [
    "Que faire en cas d'odeur de brûlé sur une machine ?",
    "Comment vérifier le niveau d'huile d'un compresseur ?",
    "Pourquoi une alarme de niveau bas se déclenche-t-elle ?",
    "Comment contrôler l'état d'un filtre à air ?",
]


def journal(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def format_prompt(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )


def charger_modele(nom: str):
    tokenizer = AutoTokenizer.from_pretrained(nom)
    modele = AutoModelForCausalLM.from_pretrained(nom, dtype=DTYPE)
    modele.eval()
    return tokenizer, modele


def nouveau_lora(modele_base):
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    return get_peft_model(modele_base, config)


def encoder(tokenizer, paires: list[tuple[str, str]]):
    """Encode (prompt, réponse) : labels = -100 sur le prompt, ids de la réponse ailleurs."""
    exemples = []
    for question, reponse in paires:
        prompt = format_prompt(tokenizer, question)
        ids_prompt = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids_reponse = tokenizer(reponse + tokenizer.eos_token, add_special_tokens=False)[
            "input_ids"
        ]
        exemples.append(
            {
                "input_ids": torch.tensor(ids_prompt + ids_reponse),
                "labels": torch.tensor([-100] * len(ids_prompt) + ids_reponse),
                "masque_reponse": torch.tensor([False] * len(ids_prompt) + [True] * len(ids_reponse)),
            }
        )
    return exemples


@torch.no_grad()
def generer_reponses(tokenizer, professeur, prompts: list[str], max_new_tokens: int = 28) -> list[str]:
    reponses = []
    for question in prompts:
        entree = tokenizer(format_prompt(tokenizer, question), return_tensors="pt")
        sortie = professeur.generate(
            **entree,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        reponse = tokenizer.decode(sortie[0][entree["input_ids"].shape[1]:], skip_special_tokens=True)
        reponses.append(reponse.strip())
    return reponses


@torch.no_grad()
def evaluer_eleve(
    tokenizer,
    eleve,
    exemples,
    professeur=None,
    projetee_module=None,
    avec_representation: bool = False,
) -> dict:
    """Perplexité de l'élève sur les réponses du professeur (et accord / cosinus si fournis)."""
    eleve.eval()
    pertes, accords, cosinus = [], [], []
    for i, exemple in enumerate(exemples):
        ids = exemple["input_ids"].unsqueeze(0)
        masque = exemple["masque_reponse"]
        sortie = eleve(input_ids=ids, output_hidden_states=avec_representation)
        logits = sortie.logits[0, :-1].float()
        cibles = exemple["input_ids"][1:]
        masque_cibles = masque[1:]
        if masque_cibles.any():
            perte = F.cross_entropy(logits[masque_cibles], cibles[masque_cibles])
            pertes.append(float(perte))
            if professeur is not None:
                logits_prof = professeur[i]["logits"][0][:-1][masque_cibles].float()
                accords.append(
                    float((logits[masque_cibles].argmax(-1) == logits_prof.argmax(-1)).float().mean())
                )
                if (
                    avec_representation
                    and projetee_module is not None
                    and professeur[i].get("hidden") is not None
                ):
                    h_eleve = projetee_module(sortie.hidden_states[-1][0][masque].float())
                    h_prof = professeur[i]["hidden"][0][masque].float()
                    cosinus.append(float(F.cosine_similarity(h_eleve, h_prof, dim=-1).mean()))
    resultat = {"perplexite": math.exp(sum(pertes) / len(pertes))}
    if accords:
        resultat["accord_top1_professeur"] = sum(accords) / len(accords)
    if cosinus:
        resultat["cosinus_representations"] = sum(cosinus) / len(cosinus)
    return resultat


@torch.no_grad()
def logits_professeur(professeur, exemples, avec_hidden: bool = False) -> list[dict]:
    sorties = []
    for exemple in exemples:
        ids = exemple["input_ids"].unsqueeze(0)
        sortie = professeur(
            input_ids=ids,
            output_hidden_states=avec_hidden,
        )
        sorties.append(
            {
                "logits": sortie.logits.detach(),
                "hidden": sortie.hidden_states[-1].detach() if avec_hidden else None,
            }
        )
    return sorties


def entrainer(modele, exemples, professeur_logits=None, projetee_module=None, type_distillation="reponses"):
    """Boucle d'entraînement LoRA de l'élève (poids de base gelés)."""
    modele.train()
    parametres = [p for p in modele.parameters() if p.requires_grad]
    if projetee_module is not None:
        parametres += list(projetee_module.parameters())
    optimiseur = torch.optim.AdamW(parametres, lr=1e-3)
    nb_epochs = max(1, STEPS // max(1, len(exemples)))
    for epoch in range(nb_epochs):
        total = 0.0
        for i, exemple in enumerate(exemples):
            ids = exemple["input_ids"].unsqueeze(0)
            masque = exemple["masque_reponse"][1:]
            sortie = modele(
                input_ids=ids,
                output_hidden_states=(type_distillation == "representations"),
            )
            logits = sortie.logits[0, :-1]
            if type_distillation == "reponses":
                cibles = exemple["input_ids"][1:]
                perte = F.cross_entropy(logits[masque].float(), cibles[masque])
            elif type_distillation == "distributions":
                prof = professeur_logits[i]["logits"][0][:-1][masque].float()
                perte = F.kl_div(
                    F.log_softmax(logits[masque].float() / TEMPERATURE, dim=-1),
                    F.softmax(prof / TEMPERATURE, dim=-1),
                    reduction="batchmean",
                ) * (TEMPERATURE ** 2)
                # Terme supervisé léger pour stabiliser l'apprentissage.
                cibles = exemple["input_ids"][1:]
                perte = perte + 0.5 * F.cross_entropy(logits[masque].float(), cibles[masque])
            else:  # representations
                masque_reponse = exemple["masque_reponse"]
                prof = professeur_logits[i]["hidden"][0][masque_reponse].float()
                h_eleve = projetee_module(
                    sortie.hidden_states[-1][0][masque_reponse].float()
                )
                similarite = F.cosine_similarity(h_eleve, prof, dim=-1)
                perte = (1 - similarite).mean()
                cibles = exemple["input_ids"][1:]
                perte = perte + 0.5 * F.cross_entropy(logits[masque].float(), cibles[masque])
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            total += float(perte.detach())
        journal(f"  {type_distillation}: époque {epoch + 1}/{nb_epochs}, perte moyenne {total / len(exemples):.3f}")
    modele.eval()


def main() -> None:
    debut = time.time()
    torch.manual_seed(42)
    journal(f"Chargement du professeur {TEACHER}")
    tokenizer, professeur = charger_modele(TEACHER)
    dim_professeur = professeur.config.hidden_size

    cache = SORTIE.with_name("partie3_reponses_professeur.json")
    if cache.is_file():
        journal("Réponses du professeur reprises du cache")
        contenu = json.loads(cache.read_text(encoding="utf-8"))
        reponses_train = contenu["reponses_train"]
        reponses_eval = contenu["reponses_eval"]
    else:
        journal("Génération des réponses du professeur")
        reponses_train = generer_reponses(tokenizer, professeur, PROMPTS_TRAIN)
        reponses_eval = generer_reponses(tokenizer, professeur, PROMPTS_EVAL)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(
            json.dumps(
                {
                    "professeur": TEACHER,
                    "reponses_train": reponses_train,
                    "reponses_eval": reponses_eval,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    train_paires = list(zip(PROMPTS_TRAIN[:NB_TRAIN], reponses_train[:NB_TRAIN]))
    eval_paires = list(zip(PROMPTS_EVAL[:NB_EVAL], reponses_eval[:NB_EVAL]))
    exemples_train = encoder(tokenizer, train_paires)
    exemples_eval = encoder(tokenizer, eval_paires)

    logits_train = logits_professeur(professeur, exemples_train, avec_hidden=True)
    logits_eval = logits_professeur(professeur, exemples_eval, avec_hidden=True)

    journal(f"Chargement de l'élève {STUDENT}")
    _, eleve_base = charger_modele(STUDENT)
    dim_eleve = eleve_base.config.hidden_size
    if dim_eleve != dim_professeur:
        # La projection n'est définie que pour la distillation des représentations ;
        # elle est créée plus bas. Pour les autres types, aucune projection n'est utilisée.
        pass

    resultats: dict = {
        "professeur": TEACHER,
        "eleve": STUDENT,
        "dim_professeur": dim_professeur,
        "dim_eleve": dim_eleve,
        "temperature": TEMPERATURE,
        "steps": STEPS,
        "exemples_train": len(train_paires),
        "exemples_eval": len(eval_paires),
        "methodes": {},
    }

    # Un élève neuf par méthode : même point de départ, comparaison équitable.
    for methode in ("reponses", "distributions", "representations"):
        journal(f"=== Distillation par {methode} ===")
        eleve = nouveau_lora(copy.deepcopy(eleve_base))
        projetee_module = None
        avec_representation = methode == "representations"
        if avec_representation:
            projetee_module = torch.nn.Linear(dim_eleve, dim_professeur, bias=False)
        entrainables = sum(p.numel() for p in eleve.parameters() if p.requires_grad)
        base_parametres = sum(p.numel() for p in eleve_base.parameters())
        avant = evaluer_eleve(
            tokenizer,
            eleve,
            exemples_eval,
            professeur=logits_eval if methode in ("distributions", "representations") else None,
            projetee_module=projetee_module,
            avec_representation=avec_representation,
        )
        entrainer(
            eleve,
            exemples_train,
            professeur_logits=logits_train if methode != "reponses" else None,
            projetee_module=projetee_module,
            type_distillation=methode,
        )
        apres = evaluer_eleve(
            tokenizer,
            eleve,
            exemples_eval,
            professeur=logits_eval if methode in ("distributions", "representations") else None,
            projetee_module=projetee_module,
            avec_representation=avec_representation,
        )
        resultats["methodes"][methode] = {
            "parametres_entrainables": entrainables,
            "parametres_modele_base": base_parametres,
            "ratio_entrainable": entrainables / base_parametres,
            "avant": avant,
            "apres": apres,
            "gain_perplexite": (avant["perplexite"] - apres["perplexite"]) / avant["perplexite"],
        }
        journal(f"  avant={avant} apres={apres}")
        del eleve
        gc.collect()

    resultats["duree_secondes"] = round(time.time() - debut, 1)
    resultats["exemple_reponse_professeur"] = {
        "question": PROMPTS_EVAL[0],
        "reponse": reponses_eval[0],
    }
    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    journal(f"Résultats écrits dans {SORTIE} ({resultats['duree_secondes']} s)")


if __name__ == "__main__":
    main()
