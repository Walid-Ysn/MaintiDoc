"""Page Streamlit — Parties 2 et 4 : extraction de factures et diagnostic d'équipement.

- Onglet « Extraction de facture » : photo de facture -> JSON structuré validé
  (modèle vision local, `OLLAMA_EXTRACT_MODEL` ou `OLLAMA_VISION_MODEL`).
- Onglet « Diagnostic d'équipement » : photo d'équipement en panne -> hypothèse
  de diagnostic + recherche documentaire RAG. Aucune action n'est exécutée.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

from multimodal_extraction import (
    CHAMPS,
    analyser_photo_equipement,
    evaluer_sorties,
    extraire_facture,
    get_extraction_settings,
)

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
FACTURES = ROOT / "fine_tuning" / "partie2" / "data" / "factures"
SPLITS = ("train.jsonl", "validation.jsonl", "test.jsonl", "nouvelles.jsonl")
EVAL_BASE = ROOT / "outputs" / "partie2_base_eval.json"

st.set_page_config(page_title="MaintiDoc — factures et diagnostic", page_icon="🧾", layout="wide")
st.title("Factures et diagnostic d'équipement")
st.caption(
    "Parties 2 et 4 de l'atelier : le modèle multimodal local extrait un JSON structuré "
    "d'une image, puis le résultat est relié aux manuels (RAG). Les réponses restent "
    "indicatives et ne remplacent pas un technicien habilité."
)

runtime = get_extraction_settings()
st.info(
    f"Modèle multimodal utilisé : `{runtime['extract_model']}`. "
    "Pour utiliser le modèle Qwen2.5-VL-3B fine-tuné (Partie 2), convertissez-le en GGUF, "
    "chargez-le dans Ollama et mettez son nom dans `OLLAMA_EXTRACT_MODEL`."
)


@st.cache_data
def charger_verites_terrain() -> dict[str, dict]:
    verites: dict[str, dict] = {}
    for split in SPLITS:
        chemin = FACTURES / split
        if not chemin.is_file():
            continue
        with open(chemin, encoding="utf-8") as handle:
            for ligne in handle:
                if ligne.strip():
                    ligne_json = json.loads(ligne)
                    verites[ligne_json["id"]] = ligne_json
    return verites


def verifier_image(uploaded) -> bytes | None:
    try:
        Image.open(uploaded).verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Le fichier n'est pas une image valide : {exc}")
        return None
    uploaded.seek(0)
    return uploaded.read()


onglet_facture, onglet_diagnostic = st.tabs(["🧾 Extraction de facture (Partie 2)", "🔧 Diagnostic d'équipement (Partie 4)"])

with onglet_facture:
    verites = charger_verites_terrain()
    col_gauche, col_droite = st.columns([1, 1.4])
    with col_gauche:
        source = st.radio(
            "Source de l'image",
            ["Exemple du jeu de test", "Charger une image"],
            horizontal=True,
        )
        image_bytes: bytes | None = None
        nom_image = ""
        identifiant_exemple: str | None = None
        if source == "Exemple du jeu de test":
            exemples = sorted(verites.keys(), key=lambda x: (not x.startswith("nouvelles"), x))
            if exemples:
                identifiant = st.selectbox("Facture exemple", exemples)
                chemin = FACTURES / verites[identifiant]["image"]
                if chemin.is_file():
                    image_bytes = chemin.read_bytes()
                    nom_image = f"{identifiant}.jpg"
                    identifiant_exemple = identifiant
        else:
            uploaded = st.file_uploader(
                "Image de facture (jpg, png, webp)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                image_bytes = verifier_image(uploaded)
                nom_image = Path(uploaded.name).name
        if image_bytes:
            st.image(image_bytes, caption=nom_image, width="stretch")
        extraire = st.button(
            "Extraire en JSON",
            type="primary",
            icon=":material/document_scanner:",
            disabled=image_bytes is None,
        )

    with col_droite:
        if extraire and image_bytes:
            with st.spinner(f"Extraction avec {runtime['extract_model']}…"):
                try:
                    resultat = extraire_facture(image_bytes, runtime)
                except Exception as exc:
                    st.error(f"Extraction impossible : {exc}")
                    resultat = None
            if resultat:
                st.success(
                    "Conformité du format JSON : "
                    + ("oui" if resultat["conformite_json"] else "non")
                )
                if resultat["prediction"] is not None:
                    st.json(resultat["prediction"])
                else:
                    st.warning("Le modèle n'a pas renvoyé de JSON valide.")
                    st.code(resultat["sortie_brute"], language=None)
                if identifiant_exemple and identifiant_exemple in verites:
                    ligne_ref = verites[identifiant_exemple]
                    metriques, resultats = evaluer_sorties(
                        [ligne_ref], [resultat["sortie_brute"]]
                    )
                    st.markdown("**Comparaison avec la vérité terrain**")
                    st.write(
                        f"JSON parsable : {100 * metriques['json_parseable']:.0f} % · "
                        f"Champs corrects : {100 * metriques['champs_corrects']:.0f} % · "
                        f"Facture entièrement correcte : "
                        f"{'oui' if metriques['factures_entierement_correctes'] else 'non'}"
                    )
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Champ": champ, "Correct": resultats[0]["champs_corrects"][champ]}
                                for champ in CHAMPS
                            ]
                        ),
                        hide_index=True,
                    )
                    with st.expander("Vérité terrain attendue"):
                        st.json(ligne_ref["cible"])
        elif not extraire:
            st.write(
                "Choisissez une facture puis cliquez sur « Extraire en JSON ». "
                "Le résultat est validé par le schéma de la Partie 2 (clés, types, articles)."
            )

    st.divider()
    st.subheader("Résultats de l'évaluation « Avant fine-tuning » (jeu de test)")
    if EVAL_BASE.is_file():
        donnees = json.loads(EVAL_BASE.read_text(encoding="utf-8"))
        lignes_tableau = []
        for split in ("validation", "test", "nouvelles"):
            bloc = donnees.get(split)
            if not bloc:
                continue
            m = bloc["metriques"]
            lignes_tableau.append(
                {
                    "Jeu": split,
                    "Factures": m["n"],
                    "JSON parsable (%)": round(100 * m["json_parseable"], 1),
                    "Format JSON conforme (%)": round(100 * m["conformite_json"], 1),
                    "Champs corrects (%)": round(100 * m["champs_corrects"], 1),
                    "Factures correctes (%)": round(100 * m["factures_entierement_correctes"], 1),
                }
            )
        st.dataframe(pd.DataFrame(lignes_tableau), hide_index=True)
        st.caption(
            f"Modèle évalué : {donnees.get('modele')} via Ollama, "
            f"le {donnees.get('date')}."
        )
        with st.expander("Détail par champ (jeu de test)"):
            detail = donnees.get("test", {}).get("metriques", {}).get("par_champ", {})
            if detail:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Champ": champ, "Correct (%)": round(100 * valeur, 1)}
                            for champ, valeur in detail.items()
                        ]
                    ),
                    hide_index=True,
                )
    else:
        st.caption(
            "Aucune évaluation disponible. Lancez : "
            "`python fine_tuning/partie2/eval_base_ollama.py`."
        )
    st.caption(
        "Évaluation « Après fine-tuning » : exécuter le notebook "
        "`fine_tuning/partie2/partie2_finetuning_multimodal_factures.ipynb` sur GPU. "
        "Sur ce portable sans GPU, l'entraînement n'est pas lancé. "
        "Voir l'onglet « Partie 2 » de la page « Fine-tuning et distillation »."
    )

with onglet_diagnostic:
    st.write(
        "Joignez la photo d'un équipement en panne. Le modèle multimodal propose une "
        "observation, des symptômes probables et des contrôles simples. La question "
        "documentaire générée est ensuite envoyée aux manuels indexés (RAG)."
    )
    col_gauche, col_droite = st.columns([1, 1.4])
    with col_gauche:
        photo = st.file_uploader(
            "Photo de l'équipement (jpg, png, webp)",
            type=["jpg", "jpeg", "png", "webp"],
            key="photo_equipement",
        )
        contexte = st.text_area(
            "Contexte (facultatif)",
            placeholder="Ex. : la pompe fait un bruit anormal depuis ce matin.",
        )
        analyser = st.button(
            "Analyser la photo",
            type="primary",
            icon=":material/medical_services:",
            disabled=photo is None,
        )
        photo_bytes = verifier_image(photo) if photo is not None else None
        if photo_bytes:
            st.image(photo_bytes, caption=Path(photo.name).name, width="stretch")

    with col_droite:
        if analyser and photo_bytes:
            with st.spinner(f"Analyse avec {runtime['extract_model']}…"):
                try:
                    resultat = analyser_photo_equipement(photo_bytes, runtime, contexte)
                except Exception as exc:
                    st.error(f"Analyse impossible : {exc}")
                    resultat = None
            if resultat:
                diagnostic = resultat["diagnostic"]
                if not resultat["conforme"] or not isinstance(diagnostic, dict):
                    st.warning("La réponse du modèle ne respecte pas le format attendu.")
                    st.code(resultat["sortie_brute"], language=None)
                else:
                    st.warning(
                        "Hypothèse générée par un modèle : à vérifier sur place. "
                        "Consignez l'équipement et contactez un technicien habilité."
                    )
                    st.markdown(f"**Observation** — {diagnostic['observation']}")
                    st.markdown(
                        "**Catégorie** : "
                        f"`{diagnostic['categorie']}` · **Gravité** : `{diagnostic['gravite']}`"
                    )
                    st.markdown("**Symptômes probables**")
                    for element in diagnostic["symptomes_probables"]:
                        st.markdown(f"- {element}")
                    st.markdown("**Vérifications simples (hors tension)**")
                    for element in diagnostic["verifications"]:
                        st.markdown(f"- {element}")
                    st.info(diagnostic["consigne_securite"], title="Consigne de sécurité")

                    question = diagnostic["question_documentaire"]
                    st.markdown(f"**Recherche documentaire associée** — « {question} »")
                    with st.spinner("Recherche dans les manuels indexés…"):
                        try:
                            from mcp_server import search_documents

                            recherche = search_documents(question, top_k=4)
                        except Exception as exc:
                            recherche = {"sources": [], "error": str(exc)}
                    if recherche.get("error"):
                        st.warning(recherche["error"])
                    for index_source, source in enumerate(recherche.get("sources", []), 1):
                        with st.expander(
                            f"[{index_source}] {source['file_name']} — page {source['page']} "
                            f"— {source['content_type']}"
                        ):
                            st.text(source["text"][:1500])
                    if not recherche.get("sources") and not recherche.get("error"):
                        st.caption(
                            "Aucun passage trouvé. Indexez d'abord un manuel dans la page "
                            "principale (barre latérale)."
                        )
                    st.caption(
                        "Aucun ticket n'est créé ici. La création de ticket passe par l'agent "
                        "MCP (`agent_mcp.py`) avec approbation humaine."
                    )
        elif not analyser:
            st.write("Ajoutez une photo puis cliquez sur « Analyser la photo ».")
