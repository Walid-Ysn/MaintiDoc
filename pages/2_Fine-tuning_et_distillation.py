"""Page Streamlit — Parties 1 à 4 : fine-tuning, distillation et intégration agentique.

Affiche les résultats enregistrés dans outputs/ (ignoré par Git) et les
notebooks de l'atelier. Les résultats manquants sont signalés avec la commande
à lancer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FACTURES = ROOT / "fine_tuning" / "partie2" / "data" / "factures"

st.set_page_config(page_title="MaintiDoc — fine-tuning et distillation", page_icon="🎛️", layout="wide")
st.title("Fine-tuning, distillation et intégration agentique")
st.caption(
    "Ateliers « Fine Tuning des LLMs » et « Fine Tuning Multi Modal et Distillation » (Parties 1 à 4). "
    "Les chiffres affichés proviennent des fichiers de résultats locaux."
)


def lire_json(chemin: Path) -> dict | None:
    if not chemin.is_file():
        return None
    try:
        return json.loads(chemin.read_text(encoding="utf-8"))
    except Exception:
        return None


onglet1, onglet2, onglet3, onglet4 = st.tabs(
    [
        "Partie 1 · Classification LoRA",
        "Partie 2 · Multimodal factures",
        "Partie 3 · Distillation",
        "Partie 4 · Agentique",
    ]
)

with onglet1:
    st.subheader("Adaptation de Qwen/Qwen2.5-1.5B-Instruct par LoRA (QLoRA 4 bits)")
    st.markdown(
        "Étape 1 : évaluer le modèle de base sur `validation.jsonl`. "
        "Étape 2 : entraîner un adaptateur LoRA sur `train.jsonl` (SFT), le recharger, "
        "réévaluer, puis fusionner l'adaptateur avec le modèle de base."
    )
    resultats = lire_json(OUTPUTS / "finetuning_results.json")
    if resultats:
        base = resultats.get("base", {}).get("metrics", {})
        adapte = resultats.get("adapted", {}).get("metrics", {})
        if base and adapte:
            lignes = [
                (
                    "JSON valide",
                    "json_valid_rate",
                ),
                ("Exactitude complète (3 champs)", "exact_match_rate"),
            ]
            tableau = [
                {
                    "Métrique": libelle,
                    "Modèle de base": round(100 * base.get(cle, 0), 1),
                    "Modèle + LoRA": round(100 * adapte.get(cle, 0), 1),
                    "Écart (points)": round(100 * (adapte.get(cle, 0) - base.get(cle, 0)), 1),
                }
                for libelle, cle in lignes
            ]
            for champ, valeur in adapte.get("field_accuracy", {}).items():
                tableau.append(
                    {
                        "Métrique": f"Exactitude {champ}",
                        "Modèle de base": round(100 * base.get("field_accuracy", {}).get(champ, 0), 1),
                        "Modèle + LoRA": round(100 * valeur, 1),
                        "Écart (points)": round(
                            100 * (valeur - base.get("field_accuracy", {}).get(champ, 0)), 1
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(tableau), hide_index=True)
            st.caption(
                f"Évaluation sur {base.get('samples')} exemples de validation. "
                f"Modèle : {resultats.get('model_name')}."
            )
        else:
            st.info("Résultats présents mais incomplets (blocs base/adapted absents).")
        with st.expander("Entraînement : courbes, meilleur checkpoint, surapprentissage"):
            historique = lire_json(OUTPUTS / "training_history.json")
            if historique:
                st.json(historique)
            elif (OUTPUTS / "courbes_apprentissage.png").is_file():
                st.image(str(OUTPUTS / "courbes_apprentissage.png"))
            else:
                st.caption(
                    "Historique non présent dans outputs/. Le script l'écrit pendant "
                    "l'entraînement (`finetune_classification.py`)."
                )
            st.caption(
                f"Adaptateur : `{resultats.get('adapter_dir')}` · "
                f"Modèle fusionné : `{resultats.get('merged_dir')}`"
            )
        st.caption(
            "Pour utiliser le modèle fusionné dans Ollama : convertir en GGUF puis créer un Modelfile."
        )
    else:
        st.warning(
            "Aucun résultat trouvé. Lancez : `.venv\\Scripts\\python.exe finetune_classification.py` "
            "(sortie : `outputs/finetuning_results.json`)."
        )
    st.divider()
    st.markdown(
        "**Partie 1 — Concepts** : le notebook `fine_tuning/partie1/partie1_concepts_fine_tuning.ipynb` "
        "couvre le pré-entraînement continu, SFT, RLHF/PPO/DPO, full fine-tuning, PEFT, gel des poids, "
        "matrices A et B, quantification 4 bits NF4 et réduction de la mémoire."
    )

with onglet2:
    st.subheader("Qwen/Qwen2.5-VL-3B-Instruct : extraction de factures en JSON")
    lignes_dataset = []
    for split in ("train", "validation", "test", "nouvelles"):
        chemin = FACTURES / f"{split}.jsonl"
        if chemin.is_file():
            with open(chemin, encoding="utf-8") as handle:
                lignes_dataset.append(
                    {"Jeu": split, "Factures": sum(1 for l in handle if l.strip())}
                )
    if lignes_dataset:
        st.markdown("**Jeu de données synthétique de factures**")
        st.dataframe(pd.DataFrame(lignes_dataset), hide_index=True)

    st.markdown("**Résultats « Avant fine-tuning » (modèle vision de base via Ollama)**")
    eval_base = lire_json(OUTPUTS / "partie2_base_eval.json")
    if eval_base:
        tableau = []
        for split in ("validation", "test", "nouvelles"):
            bloc = eval_base.get(split)
            if not bloc:
                continue
            m = bloc["metriques"]
            tableau.append(
                {
                    "Jeu": split,
                    "Factures": m["n"],
                    "JSON parsable (%)": round(100 * m["json_parseable"], 1),
                    "Format JSON conforme (%)": round(100 * m["conformite_json"], 1),
                    "Champs corrects (%)": round(100 * m["champs_corrects"], 1),
                    "Factures entièrement correctes (%)": round(
                        100 * m["factures_entierement_correctes"], 1
                    ),
                }
            )
        st.dataframe(pd.DataFrame(tableau), hide_index=True)
        st.caption(f"Modèle : {eval_base.get('modele')} · évalué le {eval_base.get('date')}.")
    else:
        st.caption(
            "Évaluation de base absente. Lancer : "
            "`.venv\\Scripts\\python.exe fine_tuning/partie2/eval_base_ollama.py`."
        )

    st.markdown("**Résultats « Après fine-tuning » (LoRA)**")
    eval_partie2 = lire_json(OUTPUTS / "partie2_resultats.json")
    if not eval_partie2:
        eval_partie2 = lire_json(
            ROOT / "fine_tuning" / "partie2" / "resultats" / "resultats_partie2.json"
        )
    if eval_partie2:
        metriques = eval_partie2.get("metriques", eval_partie2)
        st.json(metriques)
    else:
        st.warning(
            "Non produit sur cette machine : l'entraînement de Qwen2.5-VL-3B sur CPU prend "
            "plusieurs heures (mesuré : ≈ 0,1 jeton/s). Exécuter le notebook "
            "`fine_tuning/partie2/partie2_finetuning_multimodal_factures.ipynb` sur GPU : "
            "il écrit les courbes, les tableaux Avant / Après / Gain et "
            "`resultats/resultats_partie2.json`."
        )
    st.markdown(
        "**Notebook et métriques** : `fine_tuning/partie2/partie2_finetuning_multimodal_factures.ipynb` "
        "(LoRA sur `q_proj` et `v_proj`, `SFTConfig`, `SFTTrainer`, training loss, validation loss, "
        "learning rate, gradient norm, JSON parsable, format JSON conforme, champs corrects, "
        "factures entièrement correctes, avant / après / gain). "
        "Pour tester une facture avec le modèle local : page « Factures et diagnostic »."
    )

with onglet3:
    st.subheader("Distillation de connaissances : professeur → élève")
    st.markdown(
        "Le professeur (plus grand) transfère ses connaissances à un élève plus compact. "
        "Trois types sont étudiés :\n\n"
        "1. **Réponses** : l'élève apprend sur les réponses générées par le professeur (SFT).\n"
        "2. **Distributions** : l'élève s'aligne sur les probabilités complètes du professeur "
        "(divergence KL avec température).\n"
        "3. **Représentations** : l'élève s'aligne sur les états cachés intermédiaires du professeur "
        "(projection linéaire + perte MSE / cosinus)."
    )
    distillation = lire_json(OUTPUTS / "partie3_distillation.json")
    if distillation:
        st.write(
            f"**Démonstration exécutée sur CPU** — professeur : `{distillation.get('professeur')}`, "
            f"élève : `{distillation.get('eleve')}`, {distillation.get('exemples_train')} exemples "
            f"d'entraînement, {distillation.get('exemples_eval')} exemples d'évaluation, "
            f"{distillation.get('steps')} pas, durée {distillation.get('duree_secondes')} s."
        )
        lignes = []
        for methode, valeurs in distillation.get("methodes", {}).items():
            avant = valeurs.get("avant", {})
            apres = valeurs.get("apres", {})
            lignes.append(
                {
                    "Type": methode,
                    "Paramètres entraînables": valeurs.get("parametres_entrainables"),
                    "Part du modèle (%)": round(100 * valeurs.get("ratio_entrainable", 0), 2),
                    "Perplexité avant": round(avant.get("perplexite", 0), 2),
                    "Perplexité après": round(apres.get("perplexite", 0), 2),
                    "Gain perplexité (%)": round(100 * valeurs.get("gain_perplexite", 0), 1),
                }
            )
        st.dataframe(pd.DataFrame(lignes), hide_index=True)
        details = []
        for methode, valeurs in distillation.get("methodes", {}).items():
            avant = valeurs.get("avant", {})
            apres = valeurs.get("apres", {})
            for cle, libelle in (
                ("accord_top1_professeur", "Accord top-1 avec le professeur"),
                ("cosinus_representations", "Cosinus des représentations"),
            ):
                if cle in apres:
                    details.append(
                        {
                            "Type": methode,
                            "Métrique": libelle,
                            "Avant": round(avant.get(cle, 0), 3),
                            "Après": round(apres.get(cle, 0), 3),
                        }
                    )
        if details:
            st.dataframe(pd.DataFrame(details), hide_index=True)
        st.caption(
            "Démonstration réduite (professeur 1,5B → élève 0,5B) pour tenir sur CPU. "
            "Le script `fine_tuning/partie3/distillation.py` accepte n'importe quel couple "
            "professeur / élève (par exemple 72B → 3B) sur GPU."
        )
    else:
        st.warning(
            "Aucun résultat de distillation. Lancez : "
            "`.venv\\Scripts\\python.exe fine_tuning/partie3/distillation.py` "
            "(sortie : `outputs/partie3_distillation.json`). "
            "Voir aussi le notebook `fine_tuning/partie3/partie3_distillation.ipynb`."
        )
    st.divider()
    st.markdown("**Comparaison des techniques**")
    st.markdown(
        "| Technique | Spécialise une tâche | Réduit les paramètres entraînés | "
        "Réduit la mémoire de fine-tuning | Réduit la précision des poids | Transfère vers un modèle plus compact |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| Full fine-tuning | Oui | Non | Non | Non | Non |\n"
        "| LoRA / PEFT | Oui | Oui | Partiellement | Non | Non |\n"
        "| QLoRA (NF4) | Oui | Oui | Oui | Oui (base en 4 bits) | Non |\n"
        "| Quantification seule | Non | Non | Oui | Oui | Non |\n"
        "| Distillation | Oui | — (modèle élève plus petit) | — | Dépend de l'élève | Oui |"
    )

with onglet4:
    st.subheader("Intégration dans une architecture d'IA agentique")
    st.markdown(
        "Le modèle multimodal et le RAG sont exposés comme outils MCP et utilisés par l'agent LangGraph :\n\n"
        "- `rechercher_documents` : passages des manuels indexés (PGVector, reranker).\n"
        "- `classer_demande` : catégorie, priorité, bloquant (modèle Ollama).\n"
        "- `creer_ticket` : action sensible, approuvée par un humain avant exécution.\n"
        "- `lister_tickets`, `consulter_ticket` : lecture des tickets.\n"
        "- `extraire_facture` : extraction JSON d'une facture image (nouveau, lecture seule).\n\n"
        "L'interface ajoute : « Factures et diagnostic » (extraction d'une facture, diagnostic "
        "d'une photo d'équipement puis recherche RAG)."
    )
    st.code(
        ".venv\\Scripts\\python.exe mcp_server.py\n"
        ".venv\\Scripts\\python.exe agent_mcp.py \"Extraire la facture fine_tuning/partie2/data/factures/images/test_0001.jpg\"",
        language="powershell",
    )
    st.markdown(
        "**Notebooks Partie 4** :\n\n"
        "- `fine_tuning/partie4/partie4_notebook_pedagogique.ipynb` (version détaillée avec Markdown)\n"
        "- `fine_tuning/partie4/partie4_notebook_epure.ipynb` (version code seul)"
    )
    tickets = []
    try:
        from mcp_server import list_ticket_records

        tickets = list_ticket_records()
    except Exception as exc:
        st.caption(f"Tickets non lisibles : {exc}")
    if tickets:
        st.markdown("**Tickets enregistrés (lecture seule)**")
        st.dataframe(pd.DataFrame(tickets), hide_index=True)
    else:
        st.caption("Aucun ticket enregistré pour l'instant.")
