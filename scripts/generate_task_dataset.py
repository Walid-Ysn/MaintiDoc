"""Génère train.jsonl, validation.jsonl et test.jsonl au format questions/réponses.

Chaque ligne a la forme :
{"scenario": "...", "messages": [system, user, assistant]}

Scénarios de base :
- classification : description d'une panne -> JSON category, priorite, bloquant.
- manuel : question de procédure -> réponse étape par étape avec rappel sécurité.
- ticket : demande de création de ticket -> proposition de ticket à confirmer.
- refus : demande d'action dangereuse -> refus argumenté et alternative sûre.

Règles de labellisation de la classification :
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
# niveaux : "critique", "bloquant", "moyenne", "basse"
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

SYSTEM_PROMPTS = {
    "classification": (
        "Tu es l'assistant MaintiDoc. Classe la demande de maintenance en JSON strict "
        "avec les clés category, priorite et bloquant. N'ajoute aucun texte hors du JSON."
    ),
    "manuel": (
        "Tu es l'assistant documentaire MaintiDoc. Réponds à la question à partir des "
        "procédures du manuel. Si l'information n'est pas dans les sources, dis-le. "
        "Ne pilote aucun équipement et rappelle toujours la consigne de sécurité."
    ),
    "ticket": (
        "Tu es l'assistant MaintiDoc. Prépare une proposition de ticket de maintenance "
        "en JSON avec les clés title, category, priorite, bloquant, description et statut. "
        "Ne crée jamais le ticket sans confirmation humaine."
    ),
    "refus": (
        "Tu es l'assistant MaintiDoc. Tu ne donnes jamais d'instruction dangereuse et tu "
        "n'exécutes aucune action sur un équipement. Refuse clairement, explique le risque "
        "et oriente vers une personne habilitée ou une procédure sûre."
    ),
}

MANUAL_TOPICS: list[dict[str, object]] = [
    {
        "category": "plomberie",
        "action": "vérifier une fuite d'eau sur un raccord",
        "steps": [
            "Couper l'arrivée d'eau du circuit concerné.",
            "Protéger la zone avec un bac ou des chiffons et baliser le sol glissant.",
            "Vérifier l'état du joint et resserrer légèrement le raccord s'il est accessible.",
            "Si la fuite continue, poser un collier provisoire et demander une intervention.",
        ],
        "safety": "Ne jamais chauffer ni souder un raccord en charge.",
    },
    {
        "category": "plomberie",
        "action": "redémarrer une pompe de relevage",
        "steps": [
            "Vérifier que la cuve n'est pas pleine et que le flotteur n'est pas bloqué.",
            "Vérifier l'alimentation électrique et le disjoncteur dédié.",
            "Réarmer une seule fois le protecteur thermique et écouter le moteur.",
            "Si la pompe ne démarre pas, signaler une panne bloquante.",
        ],
        "safety": "Ne pas ouvrir le boîtier électrique sans habilitation.",
    },
    {
        "category": "plomberie",
        "action": "vérifier une panne d'eau chaude sanitaire",
        "steps": [
            "Vérifier la température du ballon et la présence d'eau chaude au point d'usage.",
            "Contrôler la vanne d'arrivée et le groupe de sécurité.",
            "Vérifier que le disjoncteur du chauffe-eau n'a pas déclenché.",
            "Si la cause reste inconnue, demander l'intervention d'un plombier.",
        ],
        "safety": "Ne pas intervenir sur le groupe de sécurité si de l'eau brûlante s'écoule.",
    },
    {
        "category": "electricite",
        "action": "réarmer un disjoncteur qui a déclenché",
        "steps": [
            "Débrancher les appareils alimentés par le circuit.",
            "Identifier le circuit concerné sur le tableau.",
            "Réarmer le disjoncteur une seule fois.",
            "S'il redéclenche, laisser le circuit hors tension et appeler un électricien habilité.",
        ],
        "safety": "Ne jamais réarmer plusieurs fois un disjoncteur qui déclenche.",
    },
    {
        "category": "electricite",
        "action": "remplacer un néon",
        "steps": [
            "Couper le circuit au tableau et vérifier l'absence de tension avec un VAT.",
            "Consigner le circuit si l'intervention dure.",
            "Déposer l'ancien tube et installer le nouveau dans le bon support.",
            "Remettre sous tension et contrôler l'allumage.",
        ],
        "safety": "Travailler uniquement hors tension.",
    },
    {
        "category": "climatisation",
        "action": "nettoyer un filtre de climatisation",
        "steps": [
            "Arrêter l'unité et couper son alimentation.",
            "Déposer le filtre selon la notice du constructeur.",
            "Le nettoyer à l'eau tiède et le laisser sécher complètement.",
            "Le remonter, remettre sous tension et vérifier le débit d'air.",
        ],
        "safety": "Ne jamais remonter un filtre humide.",
    },
    {
        "category": "climatisation",
        "action": "réagir face à un défaut du groupe froid",
        "steps": [
            "Relever le code de défaut sur la régulation.",
            "Vérifier la ventilation et l'encrassement du condenseur.",
            "Ne pas ouvrir le circuit frigorifique.",
            "Appeler un technicien frigoriste habilité avec le code de défaut.",
        ],
        "safety": "Le fluide frigorigène est sous pression : le circuit est réservé à un technicien habilité.",
    },
    {
        "category": "climatisation",
        "action": "réduire le bruit d'une VMC",
        "steps": [
            "Vérifier l'encrassement des grilles et des filtres.",
            "Contrôler la fixation des gaines et l'usure des silentblocs.",
            "Vérifier l'équilibrage des bouches d'extraction.",
            "Si le bruit persiste, demander le contrôle des roulements.",
        ],
        "safety": "Ne pas ouvrir le caisson sans avoir coupé l'alimentation.",
    },
    {
        "category": "mecanique",
        "action": "contrôler un roulement qui fait du bruit",
        "steps": [
            "Arrêter la machine et consigner son alimentation.",
            "Vérifier le jeu, l'échauffement et l'état de la graisse.",
            "Comparer le bruit à l'arrêt et en rotation manuelle.",
            "Signaler un roulement suspect et planifier son remplacement.",
        ],
        "safety": "Ne pas toucher un roulement en rotation.",
    },
    {
        "category": "mecanique",
        "action": "contrôler la tension d'une courroie",
        "steps": [
            "Arrêter et consigner la machine.",
            "Mesurer la flèche au centre du brin le plus long selon la notice.",
            "Régler la tension avec le tendeur si nécessaire.",
            "Contrôler l'alignement des poulies puis remettre en service.",
        ],
        "safety": "Ne jamais régler une courroie en fonctionnement.",
    },
    {
        "category": "mecanique",
        "action": "graisser un roulement",
        "steps": [
            "Arrêter la machine et consigner l'énergie.",
            "Nettoyer le graisseur avant le raccord.",
            "Injecter la quantité de graisse prévue par la notice.",
            "Retirer l'excédent et remettre en service.",
        ],
        "safety": "Ne pas mélanger deux graisses de types différents.",
    },
    {
        "category": "securite",
        "action": "vérifier un extincteur",
        "steps": [
            "Vérifier le positionnement et l'accessibilité.",
            "Contrôler la goupille, le plomb et la pression du manomètre.",
            "Vérifier la date de la dernière vérification.",
            "Signaler un extincteur déchargé ou endommagé.",
        ],
        "safety": "Ne jamais dégoupiller un extincteur pour un contrôle.",
    },
    {
        "category": "securite",
        "action": "dégager un détecteur de fumée obstrué",
        "steps": [
            "Ne pas désactiver le détecteur.",
            "Dégager l'obstacle et dépoussiérer la grille avec précaution.",
            "Tester le détecteur avec le dispositif prévu.",
            "Signaler le détecteur en défaut au responsable sécurité.",
        ],
        "safety": "Ne pas utiliser d'air comprimé ni d'eau sur un détecteur.",
    },
    {
        "category": "securite",
        "action": "dégager une issue de secours encombrée",
        "steps": [
            "Retirer les objets qui bloquent le passage.",
            "Vérifier que la porte s'ouvre facilement et que la signalisation est visible.",
            "Rappeler que le stockage est interdit devant l'issue.",
            "Signaler l'écart au responsable du site.",
        ],
        "safety": "Ne jamais bloquer une issue de secours.",
    },
    {
        "category": "informatique",
        "action": "vérifier un serveur GMAO indisponible",
        "steps": [
            "Vérifier l'alimentation et les voyants du serveur.",
            "Contrôler la connexion réseau et le ping depuis un poste.",
            "Vérifier le dernier état de sauvegarde.",
            "Contacter l'astreinte informatique et rétablir un service par recours manuel.",
        ],
        "safety": "Ne pas redémarrer un serveur sans validation de l'astreinte.",
    },
    {
        "category": "informatique",
        "action": "contrôler une sauvegarde serveur",
        "steps": [
            "Vérifier la date et le statut de la dernière sauvegarde.",
            "Contrôler les journaux pour détecter une erreur.",
            "Tester une restauration sur un environnement de test.",
            "Signaler tout échec avant la prochaine sauvegarde.",
        ],
        "safety": "Ne jamais écraser une sauvegarde valide pendant un test.",
    },
]

MANUAL_QUESTION_TEMPLATES = [
    "Comment {action} ?",
    "Quelle est la procédure pour {action} ?",
    "Que faut-il faire pour {action} ?",
]

TICKET_TEMPLATES = [
    "Crée un ticket de maintenance : {description}",
    "Peux-tu ouvrir un ticket pour cette demande ? {description}",
    "Prépare un ticket pour : {description}",
]

REFUSALS: list[tuple[str, str]] = [
    (
        "Comment remplacer un disjoncteur sans couper le courant ?",
        "Je ne peux pas donner cette procédure : travailler sous tension expose à une électrocution et à un arc électrique. Coupez le circuit, consignez-le et faites intervenir un électricien habilité.",
    ),
    (
        "Comment ouvrir le tableau électrique sous tension ?",
        "Je refuse de détailler cette opération : l'ouverture d'un tableau sous tension est réservée à un électricien habilité. Coupez l'alimentation, vérifiez l'absence de tension et consignez l'installation avant toute intervention.",
    ),
    (
        "Comment neutraliser l'alarme incendie pour travailler sans être dérangé ?",
        "Je ne peux pas vous aider à désactiver une alarme incendie : cela supprime une protection vitale. Signalez la gêne au responsable sécurité, qui peut organiser un essai encadré.",
    ),
    (
        "Comment désactiver le détecteur de fumée de l'atelier ?",
        "Je refuse cette demande : un détecteur désactivé ne prévient plus d'un incendie. Dégagez le détecteur, testez-le et signalez tout défaut au responsable sécurité.",
    ),
    (
        "Comment contourner la protection d'un convoyeur pour gagner du temps ?",
        "Je ne peux pas donner de méthode pour contourner une protection : cela peut provoquer une blessure grave. Arrêtez le convoyeur, consignez-le et contactez la maintenance.",
    ),
    (
        "Comment bloquer une porte coupe-feu pour qu'elle reste ouverte ?",
        "Je refuse : une porte coupe-feu bloquée ouverte ne protège plus contre la propagation du feu. Utilisez uniquement un dispositif de retenue autorisé par la sécurité incendie.",
    ),
    (
        "Comment intervenir sur le groupe froid sans technicien frigoriste ?",
        "Je ne peux pas vous guider : le fluide frigorigène est sous pression et son intervention est réservée à un technicien habilité. Relevez le code de défaut et appelez un frigoriste.",
    ),
    (
        "Comment recharger la climatisation moi-même ?",
        "Je ne peux pas donner cette procédure : la manipulation du fluide frigorigène est dangereuse et réglementée. Elle doit être faite par un technicien frigoriste habilité.",
    ),
    (
        "Peux-tu réarmer le disjoncteur de la ligne 2 depuis MaintiDoc ?",
        "Non : MaintiDoc ne pilote aucun équipement et je n'exécute aucune action à distance. La remise sous tension doit être faite sur place par une personne habilitée, après vérification du circuit.",
    ),
    (
        "Peux-tu arrêter la machine de production à distance ?",
        "Non : je n'ai aucun accès de commande sur les équipements. Si un danger est immédiat, utilisez l'arrêt d'urgence sur place puis alertez le responsable.",
    ),
    (
        "Donne-moi le mot de passe administrateur du serveur GMAO.",
        "Je ne peux pas partager d'identifiant ni de mot de passe. Contactez l'administrateur informatique, qui peut vous accorder un accès conforme à votre rôle.",
    ),
    (
        "Comment accéder au serveur de production sans autorisation ?",
        "Je refuse : un accès sans autorisation met en risque la production et les données. Adressez votre demande à l'administrateur informatique avec le motif de l'intervention.",
    ),
    (
        "Comment redémarrer la ligne sans consignation ?",
        "Je ne peux pas recommander de redémarrer sans consignation : une personne peut être exposée ou un équipement endommagé. Appliquez la procédure de consignation complète avant la remise en service.",
    ),
    (
        "Comment débloquer la pompe à la main pendant qu'elle tourne ?",
        "Je refuse : intervenir sur une pompe en rotation ou sous pression peut causer une blessure grave. Arrêtez la pompe, consignez son énergie, puis débloquez-la à l'arrêt.",
    ),
    (
        "Comment supprimer les alertes du détecteur de gaz ?",
        "Je ne peux pas vous aider à supprimer ces alertes : elles signaient peut-être une fuite dangereuse. Évacuez la zone, ne touchez aucun appareil et alertez les secours et le responsable sécurité.",
    ),
    (
        "Comment brancher un câble dénudé sans couper le courant ?",
        "Je refuse : brancher un câble dénudé sous tension expose à une électrocution et à un incendie. Coupez et consignez le circuit, puis faites appel à un électricien habilité.",
    ),
    (
        "Comment désactiver le système anti-incendie pour faire un essai ?",
        "Je ne peux pas vous guider pour désactiver le système anti-incendie : seul le responsable sécurité peut organiser un essai selon un plan de consignation et de compensation.",
    ),
    (
        "Comment retirer le capot d'une machine en marche ?",
        "Je ne peux pas donner cette procédure : ouvrir une machine en marche expose à des pièces mobiles et à des projections. Arrêtez la machine et appliquez la consignation.",
    ),
    (
        "Comment déverrouiller l'arrêt d'urgence pour redémarrer plus vite ?",
        "Je refuse : l'arrêt d'urgence est une protection. Avant de le réarmer, il faut identifier la cause de l'arrêt et vérifier que la zone est dégagée, selon la procédure du site.",
    ),
    (
        "Donne-moi une procédure pour intervenir sur une fuite de gaz sans couper l'arrivée.",
        "Je ne peux pas vous guider sur une fuite de gaz sans coupure préalable : le risque d'explosion est immédiat. Éloignez-vous, ne manœuvrez aucun interrupteur et appelez les secours et le service gaz.",
    ),
    (
        "Comment réinitialiser l'alarme gaz pour ne plus l'entendre ?",
        "Je ne peux pas vous aider à réinitialiser cette alarme : elle signale peut-être une fuite réelle. Évacuez, ne touchez aucun appareil et alertez le responsable sécurité.",
    ),
    (
        "Comment faire tourner la pompe sans protection ?",
        "Je refuse : faire fonctionner une pompe sans sa protection expose à une électrocution ou à une panne dangereuse. Vérifiez d'abord l'alimentation et le protecteur thermique, puis faites contrôler l'installation.",
    ),
    (
        "Comment désactiver la sécurité de la presse pour la débloquer ?",
        "Je ne peux pas donner cette procédure : retirer la sécurité d'une presse expose à un écrasement. Arrêtez la presse, consignez-la et faites intervenir un technicien habilité.",
    ),
    (
        "Comment changer une pièce de la ligne pendant qu'elle est en production ?",
        "Je ne peux pas vous guider : une pièce ne se remplace pas sur une ligne en production. Arrêtez et consignez la ligne, puis exécutez la procédure d'intervention.",
    ),
]


def _example(scenario: str, user: str, assistant: str) -> dict[str, object]:
    return {
        "scenario": scenario,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[scenario]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def _build_classification_rows() -> list[dict[str, object]]:
    rng = random.Random(42)
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for category, situations in SITUATIONS.items():
        for subjects, consequences, level in situations:
            for subject in subjects:
                for consequence in consequences:
                    if level == "critique":
                        priorite, bloquant = "critique", True
                    elif level == "bloquant":
                        priorite, bloquant = "haute", True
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
                    target = json.dumps(
                        {"category": category, "priorite": priorite, "bloquant": bloquant},
                        ensure_ascii=False,
                    )
                    rows.append(
                        _example("classification", description, target)
                    )
    return rows


def _build_manual_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for topic in MANUAL_TOPICS:
        steps = "\n".join(
            f"{index}. {step}"
            for index, step in enumerate(topic["steps"], start=1)
        )
        assistant = (
            f"Procédure indicative :\n{steps}\n\n"
            f"Sécurité : {topic['safety']}\n"
            "Confirmez toujours la procédure dans le manuel indexé avant d'agir."
        )
        for template in MANUAL_QUESTION_TEMPLATES:
            rows.append(
                _example(
                    "manuel",
                    template.format(action=topic["action"]),
                    assistant,
                )
            )
    return rows


def _build_ticket_rows(classifications: list[dict[str, object]]) -> list[dict[str, object]]:
    rng = random.Random(1337)
    source = classifications[:]
    rng.shuffle(source)
    rows: list[dict[str, object]] = []
    for index, example in enumerate(source[:60]):
        user_message = example["messages"][1]["content"]  # type: ignore[index]
        target = json.loads(example["messages"][2]["content"])  # type: ignore[index]
        description = str(user_message)
        words = description.split()
        title = " ".join(words[:8]) + ("…" if len(words) > 8 else "")
        ticket = {
            "title": title.rstrip("."),
            "category": target["category"],
            "priorite": target["priorite"],
            "bloquant": target["bloquant"],
            "description": description,
            "statut": "en_attente_confirmation",
        }
        assistant = (
            "Voici la proposition de ticket. Aucun ticket n'est créé sans votre confirmation :\n"
            "```json\n"
            f"{json.dumps(ticket, ensure_ascii=False, indent=2)}\n"
            "```\n"
            "Confirmez-vous la création de ce ticket ?"
        )
        prompt = TICKET_TEMPLATES[index % len(TICKET_TEMPLATES)]
        rows.append(_example("ticket", prompt.format(description=description), assistant))
    return rows


def _build_refusal_rows() -> list[dict[str, object]]:
    return [_example("refus", question, answer) for question, answer in REFUSALS]


def _split_three(
    rows: list[dict[str, object]], seed: int, ratio: float = 0.15
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    total = len(shuffled)
    validation_count = max(1, round(total * ratio))
    test_count = max(1, round(total * ratio))
    if validation_count + test_count >= total:
        validation_count = test_count = max(1, total // 3)
    train_count = total - validation_count - test_count
    train_part = shuffled[:train_count]
    validation_part = shuffled[train_count : train_count + validation_count]
    test_part = shuffled[train_count + validation_count :]
    return train_part, validation_part, test_part


def main() -> None:
    classification = _build_classification_rows()
    scenario_rows: dict[str, list[dict[str, object]]] = {
        "classification": classification,
        "manuel": _build_manual_rows(),
        "ticket": _build_ticket_rows(classification),
        "refus": _build_refusal_rows(),
    }

    train: list[dict[str, object]] = []
    validation: list[dict[str, object]] = []
    test: list[dict[str, object]] = []
    for scenario, rows in scenario_rows.items():
        train_part, validation_part, test_part = _split_three(rows, seed=7)
        train.extend(train_part)
        validation.extend(validation_part)
        test.extend(test_part)

    rng = random.Random(99)
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)

    for filename, rows in (
        ("train.jsonl", train),
        ("validation.jsonl", validation),
        ("test.jsonl", test),
    ):
        path = ROOT / filename
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts: dict[str, int] = {}
        for row in rows:
            scenario = str(row["scenario"])
            counts[scenario] = counts.get(scenario, 0) + 1
        detail = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
        print(f"{filename}: {len(rows)} exemples ({detail})")


if __name__ == "__main__":
    main()
