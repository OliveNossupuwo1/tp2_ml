# TP2 - Implémentation et Déploiement des Modèles de ML

**Auteur:** Étudiant Licence MTQ 3ème année  
**Année académique:** 2025-2026  
**Date limite:** 31 Janvier 2026 à 23h59  
**Cours:** Introduction à l'Intelligence Artificielle  
**Enseignant:** Stéphane C. K. TÉKOUABOU (PhD & Ing.)

---

## 📋 Description du Projet

Ce projet implémente et compare différentes méthodes de Machine Learning sur deux problèmes:
1. **Classification binaire** sur le dataset Census (prédiction du revenu)
2. **Régression** sur le dataset Auto-MPG (prédiction de la consommation)

---

## 🗂️ Structure du Projet

```
tp2_ml_project/
│
├── census.csv                          # Dataset pour la classification
├── auto-mpg.csv                        # Dataset pour la régression
│
├── partie1_classification.py           # Script Partie 1 (Classification)
├── partie2_regression.py               # Script Partie 2 (Régression)
├── run_all.py                          # Script master pour tout exécuter
│
├── README.md                           # Ce fichier
├── requirements.txt                    # Dépendances Python
│
├── census.pkl                          # Modèle optimal Partie 1 (généré)
├── scaler_census.pkl                   # Scaler Partie 1 (généré)
├── auto-mpg.pkl                        # Modèle optimal Partie 2 (généré)
├── scaler_auto_mpg.pkl                 # Scaler Partie 2 (généré)
│
└── *.png                               # Graphiques générés (17+ fichiers)
```

---

## 🚀 Installation

### Prérequis
- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Installation des dépendances

```bash
pip install -r requirements.txt
```

Les bibliothèques nécessaires:
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- pickle (inclus par défaut)

---

## ▶️ Exécution

### Option 1: Exécuter tout le projet automatiquement (RECOMMANDÉ)

```bash
python run_all.py
```

Ce script exécute automatiquement:
1. Partie 1 - Classification
2. Partie 2 - Régression

⏱️ **Durée estimée:** 5-15 minutes selon votre machine

### Option 2: Exécuter les parties séparément

**Partie 1 uniquement:**
```bash
python partie1_classification.py
```

**Partie 2 uniquement:**
```bash
python partie2_regression.py
```

---

## 📊 Partie 1: Classification (Census Dataset)

### Objectif
Prédire si le revenu d'une zone géographique est >50K$ ou ≤50K$

### Contenu du script
- **Section A:** Description et visualisation des données
  - Analyse exploratoire complète
  - Pairplot et matrices de corrélation
  
- **Section B:** Validation croisée
  - Arbres de décision
  - GridSearchCV pour optimisation
  
- **Section C:** Bagging et Random Forest
  - Étude de l'influence du nombre d'arbres (B)
  - Optimisation du paramètre p (max_features)
  
- **Section D:** Gradient Boosting
  - Early stopping
  - Optimisation complète
  
- **Section E:** Sélection de variables
  - Feature importance pour chaque modèle
  
- **Section F:** Courbes ROC et AUC
  - Comparaison des performances

### Modèles testés
1. K-Nearest Neighbors (KNN)
2. Decision Tree
3. Random Forest
4. Gradient Boosting

### Graphiques générés (17 fichiers)
1. `01_analyse_exploratoire.png` - Vue d'ensemble des données
2. `02_pairplot.png` - Relations entre variables
3. `03_correlation_matrix.png` - Matrice de corrélation
4. `04_confusion_matrix_knn.png` - Performance KNN
5. `05_knn_k_parameter.png` - Optimisation de k
6. `06_models_comparison.png` - Comparaison initiale
7. `07_decision_tree.png` - Visualisation de l'arbre
8. `08_tree_max_depth.png` - Influence de la profondeur
9. `09_grid_search_results.png` - Résultats GridSearch
10. `10_bagging_results.png` - Performances Bagging
11. `11_random_forest_p_optimization.png` - Optimisation RF
12. `12_gradient_boosting_early_stopping.png` - Convergence GB
13. `13_ensemble_comparison.png` - Comparaison finale
14. `14_feature_importances.png` - Variables importantes
15. `15_roc_curves.png` - Courbes ROC
16. `16_auc_comparison.png` - Comparaison AUC
17. `17_final_confusion_matrix.png` - Matrice finale

### Fichiers de sortie
- `census.pkl` - Meilleur modèle sauvegardé
- `scaler_census.pkl` - Scaler pour normalisation

---

## 📈 Partie 2: Régression (Auto-MPG Dataset)

### Objectif
Prédire la consommation de carburant (MPG) d'une voiture

### Contenu du script
- Exploration et visualisation des données
- Gestion des valeurs manquantes (horsepower)
- KNN sans normalisation
- KNN avec normalisation (StandardScaler)
- Comparaison de 8 algorithmes de régression
- Analyse des résidus

### Modèles testés
1. K-Nearest Neighbors (KNN)
2. Linear Regression
3. Ridge Regression
4. Lasso Regression
5. Decision Tree
6. Random Forest
7. Gradient Boosting
8. Support Vector Regression (SVR)

### Métriques utilisées
- **MAE** (Mean Absolute Error): Erreur moyenne absolue
- **MSE** (Mean Squared Error): Erreur quadratique moyenne
- **RMSE** (Root Mean Squared Error): Racine de MSE
- **R²** (R-squared): Coefficient de détermination

### Graphiques générés (7 fichiers)
1. `01_auto_mpg_exploration.png` - Exploration complète
2. `02_correlation_matrix.png` - Corrélations
3. `03_knn_k_parameter_no_norm.png` - KNN sans normalisation
4. `04_normalization_comparison.png` - Effet normalisation
5. `05_knn_k_parameter_with_norm.png` - KNN avec normalisation
6. `06_models_comparison_all.png` - Comparaison tous modèles
7. `07_predictions_vs_reality.png` - Prédictions vs réalité

### Fichiers de sortie
- `auto-mpg.pkl` - Meilleur modèle sauvegardé
- `scaler_auto_mpg.pkl` - Scaler pour normalisation

---

## 📝 Résultats Attendus

### Partie 1 (Classification)
- **Meilleur modèle attendu:** Random Forest ou Gradient Boosting
- **Score R² attendu:** > 0.85
- **AUC attendu:** > 0.90

### Partie 2 (Régression)
- **Meilleur modèle attendu:** Gradient Boosting ou Random Forest
- **Score R² attendu:** > 0.85
- **MAE attendu:** < 3 mpg

---

## 🎨 Caractéristiques Visuelles

Tous les graphiques sont générés avec:
- **Haute résolution:** 300 DPI
- **Couleurs harmonieuses:** Palette husl de Seaborn
- **Style professionnel:** seaborn-darkgrid
- **Annotations claires:** Valeurs sur les barres, légendes explicites

---

## 🔍 Explications Pédagogiques

### KNN (K-Nearest Neighbors)
- **Principe:** Classification/régression basée sur la distance
- **Paramètre k:** Nombre de voisins à considérer
- **Importance normalisation:** CRUCIALE car basé sur distances

### Random Forest
- **Principe:** Ensemble d'arbres de décision
- **Bagging:** Agrégation par bootstrap
- **max_features (p):** Nombre de features par split

### Gradient Boosting
- **Principe:** Apprentissage séquentiel
- **Paramètres clés:** 
  - n_estimators (B): nombre d'arbres
  - learning_rate: taux d'apprentissage
  - max_depth: profondeur des arbres

---

## 📊 Interprétation des Métriques

### Pour la Classification
- **Accuracy:** % de prédictions correctes
- **Précision:** Parmi les positifs prédits, % vrais positifs
- **Rappel:** Parmi les vrais positifs, % détectés
- **AUC:** Qualité globale du classifieur (0.5-1.0)

### Pour la Régression
- **MAE:** Erreur moyenne en valeur absolue
- **MSE:** Erreur quadratique (pénalise grosses erreurs)
- **RMSE:** Même unité que la variable cible
- **R²:** % de variance expliquée (0-1)

---

## ⚠️ Notes Importantes

1. **Temps d'exécution:** Les GridSearchCV peuvent prendre du temps
2. **Mémoire:** Les Random Forest utilisent beaucoup de RAM
3. **Reproductibilité:** random_state=42 partout pour résultats identiques
4. **Graphiques:** Vérifiez que tous les PNG sont générés

---

## 🐛 Dépannage

### Erreur "Module not found"
```bash
pip install --upgrade -r requirements.txt
```

### Erreur de mémoire
Réduire n_estimators dans Random Forest et Gradient Boosting

### Graphiques ne s'affichent pas
Vérifier que matplotlib est installé correctement

---

## 📚 Pour Aller Plus Loin

### Partie 3 (À faire individuellement)
1. Choisir un nouveau dataset (Kaggle, UCI ML Repository)
2. Appliquer les techniques apprises
3. Créer un déploiement avec Streamlit

### Suggestions de datasets
- Classification: Titanic, Iris, Wine Quality
- Régression: Boston Housing, California Housing

---

## 📧 Support

Pour toute question sur le code:
1. Relire les commentaires dans les scripts
2. Consulter la documentation scikit-learn
3. Contacter l'enseignant: stekouabou@universitedesaintjean.com

---

## ✅ Checklist Avant Soumission

- [ ] Partie 1 exécutée avec succès
- [ ] Partie 2 exécutée avec succès
- [ ] Tous les graphiques générés
- [ ] Modèles .pkl créés
- [ ] Rapport PDF rédigé (avec graphiques)
- [ ] Code Python joint (notebook ou .py)
- [ ] Partie 3 complétée (dataset personnel)
- [ ] Tout compressé en .zip
- [ ] Envoyé avant le 31/01/2026 23h59

---

## 📄 Licence

Ce projet est réalisé dans le cadre académique de la Licence MTQ 3ème année.
Université Saint Jean - École de Management

---

**Bonne chance ! 🎓🚀**
