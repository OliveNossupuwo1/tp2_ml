# 🏠 PARTIE 3 : PRÉDICTION DES PRIX IMMOBILIERS

**Dataset:** California Housing (intégré à scikit-learn)  
**Type:** Régression  
**Objectif:** Prédire le prix médian des maisons

---

## 📊 À PROPOS DU DATASET

### California Housing Dataset
- **Source:** scikit-learn (basé sur recensement 1990)
- **Taille:** 20,640 maisons
- **Région:** Californie, USA
- **Variables:** 8 features + 1 cible

### Variables disponibles:
1. **MedInc** - Revenu médian du quartier (×10,000$)
2. **HouseAge** - Âge médian des maisons (années)
3. **AveRooms** - Nombre moyen de pièces par logement
4. **AveBedrms** - Nombre moyen de chambres par logement
5. **Population** - Population du quartier
6. **AveOccup** - Occupation moyenne (personnes/logement)
7. **Latitude** - Latitude géographique
8. **Longitude** - Longitude géographique
9. **Price** - Prix médian des maisons (CIBLE, en $)

---

## 🚀 EXÉCUTION

### Méthode Simple (RECOMMANDÉE)
```bash
python partie3_house_prices.py
```

Le dataset est **automatiquement téléchargé** depuis scikit-learn !  
Pas besoin de fichier externe. 

⏱️ **Durée:** ~3-5 minutes

---

## 📈 CE QUE FAIT LE SCRIPT

### 1. CHARGEMENT & EXPLORATION
- ✅ Téléchargement automatique du dataset
- ✅ Statistiques descriptives complètes
- ✅ Visualisations exploratoires (9 graphiques)
- ✅ Matrice de corrélation
- ✅ Carte géographique des prix

### 2. PRÉPARATION DES DONNÉES
- ✅ Séparation train/test (80/20)
- ✅ Normalisation (StandardScaler)
- ✅ Aucune valeur manquante à traiter

### 3. ENTRAÎNEMENT DE 10 MODÈLES
1. Linear Regression
2. Ridge
3. Lasso
4. ElasticNet
5. K-Nearest Neighbors (KNN)
6. Decision Tree
7. Random Forest ⭐
8. Extra Trees
9. Gradient Boosting ⭐
10. Support Vector Regression (SVR)

### 4. COMPARAISON & ANALYSE
- ✅ Tableaux comparatifs (MAE, RMSE, R²)
- ✅ Graphiques de performance
- ✅ Analyse du meilleur modèle
- ✅ Prédictions vs Réalité
- ✅ Analyse des résidus
- ✅ Feature importance

### 5. OPTIMISATION (OPTIONNEL)
- ✅ GridSearchCV pour Random Forest / Gradient Boosting
- ✅ Recherche des meilleurs hyperparamètres
- ✅ Amélioration des performances

### 6. SAUVEGARDE
- ✅ Modèle optimal sauvegardé (partie3_house_prices.pkl)
- ✅ Scaler sauvegardé (partie3_scaler.pkl)

---

## 📊 RÉSULTATS ATTENDUS

### Performances typiques:
- **R² Score:** 0.80 - 0.85 (80-85% de variance expliquée)
- **MAE:** $30,000 - $45,000
- **RMSE:** $45,000 - $65,000

### Meilleurs modèles généralement:
1. 🥇 **Random Forest** - Souvent le meilleur
2. 🥈 **Gradient Boosting** - Très performant
3. 🥉 **Extra Trees** - Proche de Random Forest

---

## 🎨 GRAPHIQUES GÉNÉRÉS

Le script crée **5 fichiers PNG** :

1. **partie3_01_exploration.png**
   - 9 visualisations exploratoires
   - Distribution des prix
   - Corrélations avec variables
   - Carte géographique

2. **partie3_02_correlation_matrix.png**
   - Matrice de corrélation complète
   - Heatmap colorée

3. **partie3_03_models_comparison.png**
   - Comparaison des 10 modèles
   - MAE, RMSE, R² pour chaque modèle
   - Train vs Test

4. **partie3_04_best_model_analysis.png**
   - Prédictions vs Valeurs réelles
   - Analyse des résidus
   - Distribution des erreurs

5. **partie3_05_feature_importance.png** (si applicable)
   - Importance des variables
   - Classement des features

---

## 💡 POINTS CLÉS POUR VOTRE RAPPORT

### Ce que vous devez expliquer:

1. **Choix du Dataset**
   - Pourquoi California Housing?
   - Pertinence pour un problème de régression
   - Taille et qualité des données

2. **Méthodologie**
   - Exploration et nettoyage des données
   - Choix des modèles testés
   - Normalisation (pourquoi StandardScaler?)

3. **Résultats**
   - Quel modèle est le meilleur? Pourquoi?
   - Interprétation du R², MAE, RMSE
   - Erreur relative (% du prix moyen)

4. **Variables Importantes**
   - Quelles variables influencent le plus le prix?
   - Explication économique/géographique

5. **Analyse des Erreurs**
   - Le modèle sur-estime ou sous-estime?
   - Y a-t-il des patterns dans les résidus?
   - Où le modèle se trompe le plus?

6. **Comparaison avec Parties 1 & 2**
   - Similitudes et différences
   - Leçons apprises
   - Modèles qui marchent bien dans tous les cas

---

## 🔍 INTERPRÉTATION DES MÉTRIQUES

### R² (R-squared) = 0.82
→ Le modèle explique **82%** de la variance des prix  
→ C'est **très bon** pour un problème de régression réel

### MAE = $35,000
→ En moyenne, le modèle se trompe de **$35,000**  
→ Sur un prix moyen de ~$200,000, c'est **17.5% d'erreur**

### RMSE = $50,000
→ Erreur typique de **±$50,000**  
→ Pénalise plus les grosses erreurs que MAE

### Variables Importantes (typiquement):
1. 🥇 **MedInc** (Revenu médian) - Forte corrélation avec prix
2. 🥈 **Latitude/Longitude** - Localisation cruciale
3. 🥉 **AveRooms** - Taille du logement

---

## ⚙️ OPTIMISATION (OPTIONNEL)

Si vous voulez améliorer les résultats:

### Pour Random Forest:
```python
# Testez ces paramètres:
n_estimators: [100, 200, 300]
max_depth: [10, 20, None]
min_samples_split: [2, 5, 10]
```

### Pour Gradient Boosting:
```python
# Testez ces paramètres:
n_estimators: [100, 200]
learning_rate: [0.05, 0.1, 0.2]
max_depth: [3, 5, 7]
```

---

## 🎯 UTILISATION DU MODÈLE SAUVEGARDÉ

### Charger et utiliser:
```python
import pickle
import numpy as np

# Charger le modèle et le scaler
with open('partie3_house_prices.pkl', 'rb') as f:
    model = pickle.load(f)

with open('partie3_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Faire une prédiction
# Format: [MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]
nouvelle_maison = [[8.0, 30, 6.5, 3.0, 1500, 3.2, 34.2, -118.3]]
nouvelle_maison_scaled = scaler.transform(nouvelle_maison)
prix_predit = model.predict(nouvelle_maison_scaled)

print(f"Prix prédit: ${prix_predit[0]:,.2f}")
```

---

## 📚 RESSOURCES

### Dataset:
- Documentation scikit-learn: https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset
- Article original: Pace, R. Kelley and Ronald Barry (1997)

### Modèles utilisés:
- Random Forest: https://scikit-learn.org/stable/modules/ensemble.html#forest
- Gradient Boosting: https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting

---

## ✅ CHECKLIST RAPPORT

Pour votre rapport PDF, incluez:

- [ ] Introduction (pourquoi California Housing?)
- [ ] Description du dataset (taille, variables)
- [ ] Graphiques d'exploration (pairplot, corrélations)
- [ ] Méthodologie (normalisation, train/test split)
- [ ] Comparaison des 10 modèles (tableau + graphiques)
- [ ] Analyse du meilleur modèle (résidus, prédictions)
- [ ] Feature importance (variables les plus importantes)
- [ ] Interprétation des résultats (R², MAE, RMSE)
- [ ] Erreurs typiques et limites du modèle
- [ ] Conclusion (ce que vous avez appris)
- [ ] Comparaison avec Parties 1 et 2

---

## 🎓 CONSEILS POUR LE RAPPORT

### Ce qui rend un bon rapport:

1. **Clarté:** Expliquez simplement, évitez le jargon inutile
2. **Visuel:** Intégrez TOUS les graphiques générés
3. **Analyse:** Ne listez pas juste les chiffres, INTERPRÉTEZ-les
4. **Critique:** Discutez des limites de votre approche
5. **Personnel:** Ajoutez vos observations et réflexions

### Exemples de bonnes analyses:

❌ **Mauvais:** "Le R² est de 0.82"

✅ **Bon:** "Avec un R² de 0.82, notre modèle Random Forest explique 82% de la 
variance des prix immobiliers. Cela signifie qu'il capture bien les facteurs 
principaux influençant les prix, mais il reste 18% de variance non expliquée, 
probablement due à des facteurs non mesurés comme la qualité de construction 
ou la proximité des écoles."

---

**Bonne chance! 🏠🚀**
