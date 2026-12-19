"""Génère train.jsonl et validation.jsonl pour la classification de tâches de maintenance.

Chaque ligne contient une description en texte libre et la cible :
category, priorite, bloquant.
Règles de labellisation :
- bloquant = true si la tâche empêche la production ou l'usage de l'équipement.
- priorite = critique : danger immédiat ou arrêt total.
- priorite = haute : panne bloquante ou dégradation importante.
- priorite = moyenne : dégradation gênante avec contournement possible.
- priorite = basse : confort, esthétique ou préventif mineur.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (catégorie, [sujets], [actions], niveau de gravité)
# niveaux : "critique", "bloquant", "haute", "moyenne", "basse"
SITUATIONS: dict[str, list[tuple[list[str], list[str], str]]] = {
    "plomberie": [
        (
            ["une fuite d'eau importante", "une rupture de canalisation", "une fuite sous pression"],
            ["inonde la zone de production", "menace le tableau électrique voisin", "provoque un arrêt total de l'atelier"],
            "critique",
        ),
        (
            ["le réseau d'eau chaude sanitaire", "la pompe de relevage", "la canalisation principale"],
            ["est complètement hors service et bloque les sanitaires", "est bouché et empêche l'activité de la ligne", "ne fonctionne plus et bloque le nettoyage des cuves"],
            "bloquant",
        ),
        (
            ["un robinet", "un siphon", "une chasse d'eau", "un joint de raccord"],
            ["goutte en continu", "fuit légèrement", "se desserre progressivement"],
            "moyenne",
        ),
        (
            ["le mitigeur du vestiaire", "le flexible de douche", "l'écoulement du lavabo"],
            ["est entartré", "a un débit réduit", "s'écoule lentement"],
            "basse",
        ),
    ],
    "electricite": [
        (
            ["un câble dénudé", "une armoire électrique", "un disjoncteur"],
            ["produit des étincelles et une odeur de brûlé", "chauffe anormalement et présente un risque d'incendie", "a déclenché avec de la fumée"],
            "critique",
        ),
        (
            ["le tableau électrique de la ligne 2", "l'alimentation du convoyeur principal", "le circuit des pompes"],
            ["est hors tension et bloque la production", "est en défaut et arrête toute la ligne", "ne délivre plus de courant et bloque l'atelier"],
            "bloquant",
        ),
        (
            ["une prise de courant", "un luminaire", "un interrupteur"],
            ["fonctionne par intermittence", "grésille sans danger apparent", "a un faux contact"],
            "moyenne",
        ),
        (
            ["l'éclairage du couloir", "une lampe de bureau", "le remplacement d'un néon"],
            ["clignote", "est faible", "doit être changé en préventif"],
            "basse",
        ),
    ],
    "climatisation": [
        (
            ["le groupe de climatisation", "la centrale de traitement d'air", "le compresseur de froid"],
            ["dégage de la fumée et une odeur de brûlé", "présente une surchauffe dangereuse", "provoque une alerte incendie"],
            "critique",
        ),
        (
            ["la climatisation de la salle serveur", "la ventilation de l'atelier", "le groupe froid de production"],
            ["est en panne et bloque les équipements", "est arrêté et interrompt la production", "ne refroidit plus et bloque l'activité"],
            "bloquant",
        ),
        (
            ["un filtre à air", "un thermostat", "une gaine de ventilation"],
            ["est encrassé et réduit le confort", "dérive et chauffe trop la salle", "vibre et gêne les postes"],
            "moyenne",
        ),
        (
            ["le nettoyage des filtres", "le réglage d'une grille", "l'entretien préventif de la VMC"],
            ["est à planifier", "est recommandé", "doit être fait ce trimestre"],
            "basse",
        ),
    ],
    "mecanique": [
        (
            ["un roulement de convoyeur", "un arbre de transmission", "un palier de broyeur"],
            ["casque et menace de rupture avec risque de blessure", "frotte violemment et bloque la ligne", "a cédé et arrête toute la production"],
            "critique",
        ),
        (
            ["la courroie du convoyeur principal", "l'engrenage du réducteur", "le moteur de la pompe industrielle"],
            ["est cassé et bloque la ligne", "est bloqué et arrête la production", "ne tourne plus et immobilise l'atelier"],
            "bloquant",
        ),
        (
            ["un palier", "un accouplement", "une chaîne de transmission"],
            ["vibre anormalement", "fait un bruit de cliquetis", "s'use plus vite que prévu"],
            "moyenne",
        ),
        (
            ["la graissage d'un axe", "l'alignement d'un support", "la peinture d'un carter"],
            ["est à prévoir", "peut attendre la prochaine maintenance", "est cosmétique"],
            "basse",
        ),
    ],
    "securite": [
        (
            ["un extincteur", "un détecteur de fumée", "une issue de secours"],
            ["est inaccessible et crée un danger immédiat", "est obstrué en cas d'évacuation", "est manquant sur une zone à risque"],
            "critique",
        ),
        (
            ["l'alarme incendie", "le système anti-incendie", "la porte coupe-feu"],
            ["est hors service et bloque l'ouverture du site", "est désactivé et interdit l'exploitation", "ne se ferme plus et bloque la zone"],
            "bloquant",
        ),
        (
            ["un garde-corps", "une protection de machine", "un tapis antidérapant"],
            ["est desserré", "est usé", "n'est plus conforme sans risque immédiat"],
            "moyenne",
        ),
        (
            ["la signalisation d'un couloir", "une étiquette de consigne", "le marquage au sol"],
            ["est effacée", "est peu lisible", "doit être rafraîchie"],
            "basse",
        ),
    ],
    "informatique": [
        (
            ["le serveur de production", "le système de sauvegarde", "le réseau de l'usine"],
            ["est attaqué par un rançongiciel", "est hors service et coupe toute l'activité", "a subi une panne critique avec perte de contrôle"],
            "critique",
        ),
        (
            ["le serveur GMAO", "la passerelle des capteurs", "le serveur de supervision"],
            ["est en panne et bloque les interventions", "ne répond plus et empêche la production", "est indisponible et bloque les équipes"],
            "bloquant",
        ),
        (
            ["l'imprimante d'étiquettes", "un poste de travail", "la connexion Wi-Fi d'un bureau"],
            ["est lente", "se déconnecte parfois", "affiche des erreurs non bloquantes"],
            "moyenne",
        ),
        (
            ["le rangement des fichiers", "la mise à jour d'un logiciel bureautique", "l'archivage des anciens rapports"],
            ["est à organiser", "peut attendre", "est une amélioration de confort"],
            "basse",
        ),
    ],
}

PREFIXES = [
    "Le technicien signale que",
    "Un opérateur rapporte que",
    "D'après le contrôle du matin,",
    "La ronde de maintenance indique que",
    "On constate que",
    "Le responsable d'atelier note que",
    "Suite à l'appel de la ligne,",
    "Un agent indique que",
]
SUFFIXES = [
    "",
    " Merci de classer cette demande.",
    " À traiter selon la priorité habituelle.",
    " Une intervention est demandée.",
    " Voir si cela nécessite une action immédiate.",
    " La demande vient de l'équipe de production.",
]


def build_examples(min_per_category: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    examples: list[dict[str, object]] = []
    seen: set[str] = set()
    for category, situations in SITUATIONS.items():
        for subjects, consequences, level in situations:
            for subject in subjects:
                for consequence in consequences:
                    if level == "critique":
                        priorite, bloquant = "critique", True
                    elif level == "bloquant":
                        priorite, bloquant = "haute", True
                    elif level == "haute":
                        priorite, bloquant = "haute", False
                    elif level == "moyenne":
                        priorite, bloquant = "moyenne", False
                    else:
                        priorite, bloquant = "basse", False
                    prefix = rng.choice(PREFIXES)
                    suffix = rng.choice(SUFFIXES)
                    description = f"{prefix} {subject} {consequence}.{suffix}".replace("  ", " ")
                    description = description[0].upper() + description[1:]
                    if description in seen:
                        continue
                    seen.add(description)
                    examples.append(
                        {
                            "description": description,
                            "category": category,
                            "priorite": priorite,
                            "bloquant": bloquant,
                        }
                    )
    rng.shuffle(examples)
    return examples


def split_examples(examples: list[dict[str, object]], seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, object]]] = {}
    for example in examples:
        by_category.setdefault(str(example["category"]), []).append(example)
    train: list[dict[str, object]] = []
    validation: list[dict[str, object]] = []
    for rows in by_category.values():
        rng.shuffle(rows)
        validation_count = max(4, round(len(rows) * 0.25))
        validation.extend(rows[:validation_count])
        train.extend(rows[validation_count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def main() -> None:
    examples = build_examples(min_per_category=10, seed=42)
    train, validation = split_examples(examples, seed=7)
    for filename, rows in (("train.jsonl", train), ("validation.jsonl", validation)):
        path = ROOT / filename
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{filename}: {len(rows)} exemples")


if __name__ == "__main__":
    main()
