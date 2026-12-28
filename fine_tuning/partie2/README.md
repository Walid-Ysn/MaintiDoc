# Partie 2 — Fine-tuning multimodal pour l'extraction de factures

Ce dossier contient l'atelier de fine-tuning multimodal de `Qwen/Qwen2.5-VL-3B-Instruct` : à partir d'une facture fournie sous forme d'image, le modèle produit un objet JSON structuré (numéro, date, fournisseur, client, articles, totaux, devise).

## Contenu

- `partie2_finetuning_multimodal_factures.ipynb` : notebook complet (étapes 1 à 13 de l'énoncé).
- `generate_invoices_dataset.py` : générateur déterministe du jeu de données synthétique.
- `data/factures/` : 52 factures JPEG et leurs vérités terrain JSON (`train.jsonl` 32, `validation.jsonl` 8, `test.jsonl` 8, `nouvelles.jsonl` 4).
- `resultats/` : créé à l'exécution du notebook (`courbes_apprentissage.png`, `historique_entrainement.json`, `resultats_partie2.json`).

## Jeu de données

Chaque ligne JSONL a la forme :

```json
{"id": "train_0001", "image": "images/train_0001.jpg", "cible": {
  "numero_facture": "FAC-2026-0001", "date": "2026-03-04",
  "fournisseur": "Atlas Fournitures SARL", "client": "École Arts et Métiers",
  "articles": [{"designation": "...", "quantite": 6, "prix_unitaire": 65.0, "total": 390.0}],
  "total_ht": 8130.0, "taux_tva": 14.0, "montant_tva": 1138.2,
  "total_ttc": 9268.2, "devise": "MAD"}}
```

Les factures sont synthétiques (aucune donnée réelle) : 8 fournisseurs, 6 clients, 20 articles, taux de TVA 20/14/10/7 %, devises MAD et EUR, 1 à 4 lignes d'articles. Pour régénérer le jeu : `python fine_tuning/partie2/generate_invoices_dataset.py`.

## Étapes du notebook

1. Dépendances (`transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `torchvision`, `Pillow`, `pandas`, `matplotlib`).
2. Chargement et exploration du jeu de données.
3. Choix du périphérique (CUDA, MPS ou CPU).
4. Processeur multimodal et modèle avec `AutoProcessor` (base en 4 bits NF4 + double quantification sur CUDA/CPU).
5. Prompts multimodaux et exemples structurés en image / prompt / completion (`completion_only_loss=True`).
6. Métriques : JSON parsable, conformité du format JSON, champs correctement extraits, factures entièrement correctes.
7. Évaluation du modèle de base (prompt engineering).
8. LoRA sur `q_proj` et `v_proj` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) et `SFTConfig`.
9. Entraînement avec `SFTTrainer`.
10. Courbes (training loss, validation loss, learning rate, gradient norm), meilleur checkpoint, détection du surapprentissage.
11. Rechargement de l'adaptateur, évaluation après fine-tuning, tableau Avant / Après / Gain.
12. Test sur les 4 nouvelles factures.
13. Enregistrement des résultats dans `resultats/resultats_partie2.json`.

## Exécution

GPU recommandé. Sur un portable sans GPU, l'exécution complète est très lente : chargement 4 bits en ≈ 60 s (≈ 3,2 Go de RAM), génération mesurée à ≈ 0,1 jeton/s et entraînement à ≈ 3 min par exemple (facture 640 × 860, environ 1 050 jetons).

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe -m pip install torchvision
.\\.venv\\Scripts\\python.exe fine_tuning/partie2/generate_invoices_dataset.py
```

Ouvrir ensuite le notebook dans Jupyter, VS Code ou Colab. Le notebook utilise le dossier local `models/qwen2.5-vl-3b` s'il est présent (dossier ignoré par Git), sinon télécharge `Qwen/Qwen2.5-VL-3B-Instruct` depuis Hugging Face.

Variables d'environnement optionnelles :

- `PARTIE2_MODEL` : identifiant ou dossier du modèle (défaut : `Qwen/Qwen2.5-VL-3B-Instruct` ou `models/qwen2.5-vl-3b` s'il existe).
- `PARTIE2_QUANTIFIER=0` : désactive la quantification 4 bits.
- `PARTIE2_MAX_TRAIN`, `PARTIE2_MAX_VAL`, `PARTIE2_MAX_TEST`, `PARTIE2_MAX_NOUV` : limite le nombre d'exemples par jeu.
- `PARTIE2_EPOCHS`, `PARTIE2_IMAGE_MAX` : nombre d'époques et côté maximal de redimensionnement des images.
- `PARTIE2_SORTIE` : dossier de sortie (checkpoints, adaptateur, résultats).

## État d'exécution et limites

- **Avant fine-tuning — modèle de base `qwen2.5vl:3b` via Ollama** (`fine_tuning/partie2/eval_base_ollama.py`, résultats dans `outputs/partie2_base_eval.json`) :

| Jeu | Factures | JSON parsable | Format JSON conforme | Champs corrects | Factures entièrement correctes |
| --- | --- | --- | --- | --- | --- |
| validation | 8 | 100 % | 62,5 % | 87,5 % | 37,5 % |
| test | 8 | 100 % | 25,0 % | 90,0 % | 12,5 % |
| nouvelles | 4 | 100 % | 50,0 % | 90,0 % | 50,0 % |

  Sur le jeu de test, les champs les plus fragiles sont `devise` (25 %) et `fournisseur` / `total_ttc` (88 % chacun). Le modèle de base lit bien les montants mais se trompe souvent sur le format exact (types) ou sur la devise.
- **Après fine-tuning — non produit sur cette machine** : l'entraînement LoRA de `Qwen/Qwen2.5-VL-3B-Instruct` sur CPU prend plusieurs heures (génération mesurée à ≈ 0,1 jeton/s). Le notebook produit ces résultats sur GPU.
- Le pipeline complet du notebook a été testé de bout en bout sur un mini-modèle Qwen2.5-VL aléatoire (10 M paramètres, 4 exemples, 1 époque) : chargement, génération, entraînement `SFTTrainer`, checkpoints, courbes, sauvegarde et rechargement LoRA, évaluations et JSON de résultats. Les métriques de ce test sont nulles (modèle aléatoire) et ne sont pas conservées.
- Les fonctions de métriques ont été vérifiées sur le jeu de test (prédictions exactes, JSON entouré de texte, bloc Markdown, valeurs fausses, sortie non JSON).
- L'exécution réelle sur `Qwen/Qwen2.5-VL-3B-Instruct` n'a pas été menée sur ce portable sans GPU, à cause du temps de calcul mesuré ci-dessus. Sur GPU, exécuter le notebook en entier : les courbes, les tableaux Avant / Après / Gain et le JSON de résultats sont alors produits dans `resultats/`, et la section « Analyse et commentaire » du notebook permet de commenter les chiffres obtenus.
- Limites : jeu synthétique petit (52 factures) et propre ; des factures réelles (photos, scans, mises en page variées) demanderaient un jeu plus large et une évaluation humaine.
