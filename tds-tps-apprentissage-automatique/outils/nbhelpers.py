"""Petites fonctions pour écrire les notebooks (cellules Markdown et code)."""
import os
import nbformat as nbf

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

AUTEUR = "Anass ERAOUI"
ENCADRANT = "Pr. El Khatir HAIMOUDI"
FORMATION = "Master 2 DevOps et Cloud Computing"
MODULE = "Apprentissage Automatique et Profond (M/S9)"
ANNEE = "2026 – 2027"


def entete(titre, sous_titre):
    return f"""# {titre}

**{sous_titre}**

| | |
|---|---|
| **Réalisé par** | {AUTEUR} |
| **Encadrant** | {ENCADRANT} |
| **Formation** | {FORMATION} |
| **Module** | {MODULE} |
| **Année universitaire** | {ANNEE} |
"""


class Carnet:
    def __init__(self):
        self.nb = nbf.v4.new_notebook()
        self.nb.metadata["kernelspec"] = {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        }
        self.nb.metadata["language_info"] = {"name": "python"}

    def md(self, texte, tag=None):
        c = nbf.v4.new_markdown_cell(texte.strip("\n"))
        if tag:
            c.metadata["tags"] = [tag]
        self.nb.cells.append(c)

    def code(self, source, tag=None):
        c = nbf.v4.new_code_cell(source.strip("\n"))
        if tag:
            c.metadata["tags"] = [tag]
        self.nb.cells.append(c)

    def ecrire(self, chemin):
        chemin = os.path.join(RACINE, chemin)
        os.makedirs(os.path.dirname(chemin), exist_ok=True)
        nbf.write(self.nb, chemin)
