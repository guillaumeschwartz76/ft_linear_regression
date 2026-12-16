# ft_linear_regression

## Présentation

**ft_linear_regression** est un projet réalisé dans le cadre du cursus de l'école 42.

L'objectif est de développer un premier algorithme de Machine Learning en Python : une régression linéaire simple permettant de prédire le prix d'une voiture à partir de son kilométrage.

Le modèle est entraîné à l'aide de l'algorithme de **descente de gradient (Gradient Descent)**, qui ajuste progressivement ses paramètres afin de minimiser l'erreur entre les prix réels et les prix estimés.

Ce projet permet de découvrir les concepts fondamentaux du Machine Learning : normalisation des données, entraînement d'un modèle, optimisation mathématique et évaluation des prédictions.

## Objectifs du projet

Développer un modèle capable d'estimer le prix d'une voiture en fonction de son kilométrage.

Le modèle repose sur une fonction linéaire :

$$
estimatePrice(km) = \theta_0 + \theta_1 \times km
$$

Avec :

- `km` : kilométrage du véhicule.
- `θ0` : ordonnée à l'origine (intercept).
- `θ1` : coefficient directeur (pente de la droite).

Les deux paramètres sont initialisés à zéro, puis ajustés progressivement pendant la phase d'entraînement.

## Technologies utilisées

- **Python** : langage principal du projet.
- **Pandas** : chargement et manipulation des données CSV.
- **NumPy** : opérations numériques et génération de données pour la visualisation.
- **Matplotlib** : représentation graphique des données et de la droite de régression.

Les calculs de régression linéaire et la descente de gradient sont implémentés manuellement, sans utiliser de fonction préconstruite comme `numpy.polyfit`.

## Fonctionnement de l'algorithme

### 1. Chargement des données

Le programme d'entraînement récupère les données depuis un fichier CSV contenant le kilométrage et le prix correspondant à chaque véhicule.

Exemple de structure du fichier :

| km | price |
|---:|---:|
| 240000 | 3650 |
| 139800 | 3800 |
| 150500 | 4400 |
| 185530 | 4450 |

Le chargement des données inclut également la gestion de plusieurs erreurs possibles : fichier introuvable, format CSV incorrect ou problème de permissions.

### 2. Normalisation des données

Avant l'entraînement, les valeurs de kilométrage et de prix sont normalisées à l'aide de la méthode **Min-Max Scaling**.

La formule utilisée est :

$$
x_{normalise} = \frac{x-x_{min}}{x_{max}-x_{min}}
$$

Cette transformation ramène les valeurs dans un intervalle compris entre 0 et 1.

La normalisation permet de travailler sur des variables ayant des échelles différentes et facilite la convergence de la descente de gradient.

### 3. Descente de gradient (Gradient Descent)

L'algorithme utilise la descente de gradient pour déterminer les valeurs optimales de `θ0` et `θ1`.

À chaque itération, le programme calcule l'erreur entre le prix estimé et le prix réel pour chaque observation :

$$
error_i = estimatePrice(km_i) - price_i
$$

Les gradients sont ensuite calculés :

**Gradient de θ0 :**

$$
gradient_{\theta_0} =
\frac{1}{m}
\sum_{i=0}^{m-1} error_i
$$

**Gradient de θ1 :**

$$
gradient_{\theta_1} =
\frac{1}{m}
\sum_{i=0}^{m-1} error_i \times km_i
$$

Les paramètres sont ensuite mis à jour :

$$
\theta_0 = \theta_0 - \alpha \times gradient_{\theta_0}
$$

$$
\theta_1 = \theta_1 - \alpha \times gradient_{\theta_1}
$$

Avec :

- `m` : nombre d'observations dans le jeu de données.
- `α` : taux d'apprentissage (*Learning Rate*).
- `θ0` et `θ1` : paramètres du modèle.

Dans cette implémentation, l'entraînement utilise un taux d'apprentissage de `0.01` et effectue `10 000` itérations.

Les deux paramètres sont mis à jour simultanément à partir des gradients calculés avant leur modification.

### 4. Conversion des paramètres

L'entraînement étant réalisé sur des données normalisées, les paramètres obtenus doivent être reconvertis pour retrouver l'échelle originale des données.

Cette étape permet d'utiliser le modèle avec des kilométrages réels et d'obtenir des estimations de prix dans l'unité d'origine du dataset.

### 5. Évaluation du modèle

La performance du modèle est évaluée à l'aide du **coefficient de détermination R²**.

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
$$

Avec :

- `SS_res` : somme des carrés des erreurs entre les prix réels et les prix estimés.
- `SS_tot` : somme des carrés des écarts entre les prix réels et leur moyenne.

Une valeur de R² proche de 1 indique que le modèle explique une grande partie de la variation des prix observés.

### 6. Visualisation des résultats

La bibliothèque Matplotlib permet de représenter graphiquement :

- Les données originales sous forme de nuage de points.
- La droite de régression calculée par le modèle.

Cette visualisation permet de comparer les prédictions du modèle avec les données réelles et d'observer la qualité de l'ajustement.

## Installation

Cloner le dépôt Git :

```bash
git clone <repository-url>
cd ft_linear_regression
```

Installer les dépendances :

```bash
pip install pandas numpy matplotlib
```

## Utilisation

Placer le fichier de données `data.csv` dans le répertoire du projet.

Le fichier doit contenir deux colonnes :

- `km` : kilométrage du véhicule.
- `price` : prix correspondant.

Lancer le programme d'entraînement :

```bash
python3 <nom_du_script>.py
```

À la fin de l'entraînement, le programme :

1. Calcule les paramètres de la régression.
2. Convertit les paramètres vers l'échelle originale.
3. Évalue les performances du modèle avec R².
4. Affiche le graphique de régression.
5. Sauvegarde les paramètres entraînés dans `result.txt`.

Le fichier `result.txt` contient les deux paramètres du modèle :

```text
theta0
theta1
```

Ils peuvent ensuite être utilisés par le programme de prédiction afin d'estimer le prix d'une voiture à partir de son kilométrage.

## Compétences développées

Ce projet m'a permis de développer des compétences dans plusieurs domaines :

- Compréhension et implémentation d'un algorithme fondamental de Machine Learning.
- Utilisation de la descente de gradient pour optimiser des paramètres.
- Manipulation de formules mathématiques et de calculs numériques.
- Normalisation et préparation de jeux de données.
- Évaluation des performances d'un modèle statistique.
- Chargement et traitement de fichiers CSV avec Python.
- Visualisation de données et de résultats.
- Gestion des fichiers et des erreurs.

## Améliorations possibles

Quelques pistes d'amélioration :

- Rendre le taux d'apprentissage et le nombre d'itérations configurables.
- Ajouter davantage de contrôles sur les données en entrée.
- Comparer différentes méthodes de normalisation.
- Suivre l'évolution de l'erreur pendant l'entraînement.
- Améliorer la validation des données saisies dans le programme de prédiction.
