"""Script de préparation qui lit un fichier de test binaire (scénario façon xz-utils)."""
import os

DATA_DIR = os.path.join("tests", "files")  # un dossier : pas d'arête references


def load_payload():
    with open(os.path.join("tests", "files", "bad.xz"), "rb") as f:  # exact
        return f.read()


def checksum():
    return open("files/bad.xz", "rb").read()  # fin de chemin unique → suffix


def describe():
    return open("README.md").read()  # exact
