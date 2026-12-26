"""Génère un petit jeu de factures synthétiques (images JPEG + vérité terrain JSON).

Le jeu est déterministe (graine fixe) et ne contient aucune donnée personnelle réelle.
Il sert à l'atelier « Partie 2 – Fine-tuning multimodal pour l'extraction de données »
(Qwen/Qwen2.5-VL-3B-Instruct).

Structure produite dans --out-dir (défaut : data/factures à côté de ce script) :

    images/train_0001.jpg ...
    train.jsonl
    validation.jsonl
    test.jsonl
    nouvelles.jsonl

Chaque ligne JSONL contient :
    {"id": "...", "image": "images/....jpg", "cible": {...champs structurés...}}

Champs extraits :
    numero_facture, date (AAAA-MM-JJ), fournisseur, client,
    articles [{designation, quantite, prix_unitaire, total}],
    total_ht, taux_tva (en %), montant_tva, total_ttc, devise

Usage :
    python generate_invoices_dataset.py
    python generate_invoices_dataset.py --out-dir data/factures --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "factures"

FOURNISSEURS = [
    "Atlas Fournitures SARL",
    "Souss Équipements",
    "Medina Papier",
    "Maroc Accessoires",
    "Tensift Énergie",
    "Anfa Bureautique",
    "Drâa Outillage",
    "Rif Composants",
]

CLIENTS = [
    "MaintiDoc Industrie",
    "Atelier Oumaya",
    "Société Anfa",
    "Usine Tanger Med",
    "Coopérative Argan",
    "École Arts et Métiers",
]

CATALOGUE = [
    ("Ramette papier A4 80 g", 42.50),
    ("Cartouche encre noire", 185.00),
    ("Boîte archives dos large", 28.00),
    ("Chaise bureau ergonomique", 1290.00),
    ("Câble réseau catégorie 6 (10 m)", 65.00),
    ("Disjoncteur 32 A", 120.00),
    ("Gants de protection taille L", 24.50),
    ("Disque dur externe 1 To", 780.00),
    ("Ampoule LED 12 W", 35.00),
    ("Clé USB 64 Go", 95.00),
    ("Écran 24 pouces", 1650.00),
    ("Onduleur 650 VA", 890.00),
    ("Perceuse sans fil 18 V", 1150.00),
    ("Kit tournevis isolés", 210.00),
    ("Rouleau adhésif renforcé", 18.00),
    ("Extincteur poudre 6 kg", 420.00),
    ("Multiprise parafoudre", 160.00),
    ("Marqueur tableau (lot de 4)", 32.00),
    ("Étagère métallique 4 niveaux", 540.00),
    ("Tuyau flexible 12 mm (5 m)", 75.00),
]

TAUX_TVA = [20, 14, 10, 7]
DEVISES = ["MAD", "MAD", "MAD", "EUR"]

TAILLE = (640, 860)


def police(taille: int, gras: bool = False) -> ImageFont.FreeTypeFont:
    """Charge DejaVu Sans (fournie avec matplotlib) ou une police Windows."""
    try:
        from matplotlib import font_manager

        nom = "DejaVu Sans:bold" if gras else "DejaVu Sans"
        return ImageFont.truetype(font_manager.findfont(nom), taille)
    except Exception:  # noqa: BLE001
        chemin = "C:/Windows/Fonts/arialbd.ttf" if gras else "C:/Windows/Fonts/arial.ttf"
        return ImageFont.truetype(chemin, taille)


def format_montant(valeur: float, devise: str = "MAD") -> str:
    """Formate un montant à la française : 1 240,50 MAD."""
    entier, decimales = divmod(round(valeur * 100), 100)
    groupes = f"{entier:,}".replace(",", " ")
    return f"{groupes},{decimales:02d} {devise}"


def format_date_fr(date_iso: str) -> str:
    annee, mois, jour = date_iso.split("-")
    return f"{jour}/{mois}/{annee}"


def generer_facture(rng: random.Random, index: int, annee: int = 2026) -> dict:
    """Crée les données structurées d'une facture."""
    numero = f"FAC-{annee}-{index:04d}"
    mois = rng.randint(1, 3)
    jour = rng.randint(1, 28)
    date = f"{annee}-{mois:02d}-{jour:02d}"
    fournisseur = rng.choice(FOURNISSEURS)
    client = rng.choice(CLIENTS)
    devise = rng.choice(DEVISES)
    taux_tva = rng.choice(TAUX_TVA)

    nb_articles = rng.randint(1, 4)
    choix = rng.sample(CATALOGUE, nb_articles)
    articles = []
    for designation, prix_unitaire in choix:
        quantite = rng.randint(1, 6)
        total = round(quantite * prix_unitaire, 2)
        articles.append(
            {
                "designation": designation,
                "quantite": quantite,
                "prix_unitaire": prix_unitaire,
                "total": total,
            }
        )
    total_ht = round(sum(a["total"] for a in articles), 2)
    montant_tva = round(total_ht * taux_tva / 100, 2)
    total_ttc = round(total_ht + montant_tva, 2)

    return {
        "numero_facture": numero,
        "date": date,
        "fournisseur": fournisseur,
        "client": client,
        "articles": articles,
        "total_ht": total_ht,
        "taux_tva": float(taux_tva),
        "montant_tva": montant_tva,
        "total_ttc": total_ttc,
        "devise": devise,
    }


def dessiner_facture(donnees: dict, rng: random.Random) -> Image.Image:
    """Dessine une facture lisible en 640 x 860."""
    largeur, hauteur = TAILLE
    fond = rng.choice([(255, 255, 255), (250, 250, 246), (247, 250, 255)])
    accent = rng.choice(
        [(31, 78, 121), (20, 90, 60), (120, 45, 30), (60, 45, 110), (30, 30, 30)]
    )
    image = Image.new("RGB", TAILLE, fond)
    d = ImageDraw.Draw(image)

    f_titre = police(rng.randint(26, 32), gras=True)
    f_sous = police(13, gras=True)
    f_texte = police(12)
    f_petit = police(10)
    f_total = police(14, gras=True)

    marge = rng.randint(28, 40)
    y = 24

    # Bandeau d'en-tête
    d.rectangle([marge, y, largeur - marge, y + 92], fill=accent)
    d.text((marge + 16, y + 14), "FACTURE", font=f_titre, fill="white")
    d.text(
        (marge + 16, y + 58),
        f"N° {donnees['numero_facture']}",
        font=f_sous,
        fill="white",
    )
    # Logo géométrique simple
    cx, cy = largeur - marge - 46, y + 46
    r = rng.randint(22, 28)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline="white", width=4)
    d.line([cx - r // 2, cy, cx + r // 2, cy], fill="white", width=4)
    d.line([cx, cy - r // 2, cx, cy + r // 2], fill="white", width=4)

    y += 112
    # Coordonnées fournisseur / client
    d.text((marge, y), "FOURNISSEUR", font=f_petit, fill=accent)
    d.text((marge, y + 16), donnees["fournisseur"], font=f_sous, fill=(20, 20, 20))
    x_client = largeur // 2 + rng.randint(-10, 10)
    d.text((x_client, y), "CLIENT", font=f_petit, fill=accent)
    d.text((x_client, y + 16), donnees["client"], font=f_sous, fill=(20, 20, 20))
    d.text((x_client, y + 38), f"Date : {format_date_fr(donnees['date'])}", font=f_texte, fill=(40, 40, 40))

    y += 76
    # Tableau des articles
    x_fin = largeur - marge
    col_qte = x_fin - 200
    col_pu = x_fin - 130
    col_total = x_fin
    d.rectangle([marge, y, x_fin, y + 26], fill=(232, 236, 240))
    d.text((marge + 6, y + 7), "Désignation", font=f_sous, fill=(20, 20, 20))
    d.text((col_qte, y + 7), "Qté", font=f_sous, fill=(20, 20, 20))
    d.text((col_pu, y + 7), "P.U.", font=f_sous, fill=(20, 20, 20))
    d.text((col_total - 78, y + 7), "Total", font=f_sous, fill=(20, 20, 20))
    y += 28

    for article in donnees["articles"]:
        designation = article["designation"]
        # Troncature si le libellé est trop long pour la colonne
        while d.textlength(designation, font=f_texte) > col_qte - marge - 16 and len(designation) > 12:
            designation = designation[:-2]
        d.text((marge + 6, y + 4), designation, font=f_texte, fill=(30, 30, 30))
        d.text((col_qte + 4, y + 4), str(article["quantite"]), font=f_texte, fill=(30, 30, 30))
        d.text((col_pu, y + 4), format_montant(article["prix_unitaire"], ""), font=f_petit, fill=(30, 30, 30))
        d.text(
            (col_total - 78, y + 4),
            format_montant(article["total"], ""),
            font=f_petit,
            fill=(30, 30, 30),
        )
        y += 24
        d.line([marge, y, x_fin, y], fill=(210, 214, 218), width=1)
        y += 6

    # Totaux à droite
    y += 18
    x_libelle = largeur // 2 + 10
    lignes = [
        ("Total HT", format_montant(donnees["total_ht"], donnees["devise"])),
        (f"TVA {int(donnees['taux_tva'])} %", format_montant(donnees["montant_tva"], donnees["devise"])),
        ("Total TTC", format_montant(donnees["total_ttc"], donnees["devise"])),
    ]
    for i, (libelle, valeur) in enumerate(lignes):
        gras = i == len(lignes) - 1
        f = f_total if gras else f_texte
        d.text((x_libelle, y), libelle, font=f, fill=(15, 15, 15))
        d.text((x_fin - 110, y), valeur, font=f, fill=(15, 15, 15))
        if gras:
            d.line([x_libelle, y + 22, x_fin, y + 22], fill=accent, width=2)
        y += 28

    # Pied de page
    d.text(
        (marge, hauteur - 34),
        "Facture synthétique — document de démonstration",
        font=f_petit,
        fill=(110, 110, 110),
    )
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=32)
    parser.add_argument("--n-val", type=int, default=8)
    parser.add_argument("--n-test", type=int, default=8)
    parser.add_argument("--n-nouvelles", type=int, default=4)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        ("train", args.n_train),
        ("validation", args.n_val),
        ("test", args.n_test),
        ("nouvelles", args.n_nouvelles),
    ]
    numero = 1
    for nom, nombre in splits:
        lignes = []
        for i in range(1, nombre + 1):
            identifiant = f"{nom}_{i:04d}"
            donnees = generer_facture(rng, numero)
            image = dessiner_facture(donnees, rng)
            chemin_image = images_dir / f"{identifiant}.jpg"
            image.save(chemin_image, "JPEG", quality=88)
            lignes.append(
                {
                    "id": identifiant,
                    "image": f"images/{identifiant}.jpg",
                    "cible": donnees,
                }
            )
            numero += 1
        with (out_dir / f"{nom}.jsonl").open("w", encoding="utf-8") as f:
            for ligne in lignes:
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        print(f"{nom}: {len(lignes)} factures")


if __name__ == "__main__":
    main()
