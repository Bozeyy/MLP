# MLP

Perceptron multicouche écrit en Python sans bibliothèque de deep learning : neurones, couches, propagation avant et rétropropagation sont codés à la main. Le réseau est appliqué à deux problèmes : la reconnaissance de chiffres manuscrits (MNIST) et la prévision du sens de variation du prix du Bitcoin.

## Fonctionnement

- Nombre de couches et de neurones configurable.
- Fonctions d'activation sigmoïde et tangente hyperbolique.
- Apprentissage supervisé, un exemple tiré au hasard à la fois, jusqu'à atteindre l'erreur moyenne visée.

| Script | Problème | Entrée | Sortie |
|---|---|---|---|
| `Main.py` | Chiffres MNIST | Image de 28 × 28 pixels | Chiffre de 0 à 9 |
| `MainIndex.py` | Prix du Bitcoin | 99 prix de clôture successifs | Hausse ou baisse |

## Installation

Prérequis : Python 3.

```bash
git clone https://github.com/Bozeyy/MLP.git
cd MLP
pip install numpy pandas pillow
```

Les données sont incluses dans le dépôt (`donnees/` et `crypto/bitPrice.csv`).

## Utiliser le réseau

```python
from MLP import MLP
from TransfertFunction import Sigmoide

# 2 entrées, une couche cachée de 3 neurones, 1 sortie
reseau = MLP([2, 3, 1], 0.5, Sigmoide())

erreur = reseau.backPropagate([0, 1], [1])  # une étape d'apprentissage
sortie = reseau.execute([0, 1])             # une prédiction
```

## État du projet

Projet d'apprentissage, non finalisé :

- `Main.py` contient encore des marqueurs de conflit Git, à résoudre avant de pouvoir le lancer.
- La phase de test des deux scripts appelle `feed_forward`, alors que la méthode du réseau s'appelle `execute`.
- `MainIndex.py` utilise aussi `getSequences`, qui n'est pas encore écrite.

## Structure

```text
MLP.py                 Réseau, propagation et rétropropagation
Layer.py, Neuron.py    Couches et neurones
TransfertFunction.py   Fonctions d'activation
MNIST/                 Lecture des images et des étiquettes
crypto/                Prix du Bitcoin et leur lecture
donnees/               Jeu de données MNIST
```
