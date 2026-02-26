"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    TP2 - PARTIE 1 : CLASSIFICATION                           ║
║              Méthodes d'Ensemble sur Census Dataset                          ║
║                                                                              ║
║  Auteur: Étudiant Licence MTQ 3ème année                                    ║
║  Date: 2025-2026                                                             ║
║  Description: Classification binaire du revenu (>50K vs <=50K)              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
from datetime import datetime

# Scikit-learn imports
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, roc_auc_score, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print(" " * 20 + "PARTIE 1 : CLASSIFICATION - CENSUS DATASET")
print("=" * 80)
print()


# ============================================================================
# SECTION A : DESCRIPTION ET VISUALISATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("SECTION A : DESCRIPTION ET VISUALISATION DES DONNÉES")
print("=" * 80)

# Chargement des données
print("\n📊 Chargement des données census.csv...")
df = pd.read_csv('census.csv')

print("\n✅ Données chargées avec succès!")
print(f"   Dimensions: {df.shape[0]} lignes × {df.shape[1]} colonnes")

# 1) Utilisation des fonctions d'analyse
print("\n" + "-" * 80)
print("1. ANALYSE EXPLORATOIRE DES DONNÉES")
print("-" * 80)

print("\n📋 Aperçu des premières lignes:")
print(df.head())

print("\n📊 Informations générales sur le dataset:")
print(df.info())

print("\n📈 Statistiques descriptives:")
print(df.describe())

# Création de la variable cible Income binaire
# On va créer une classe basée sur le revenu médian
print("\n🎯 Création de la variable cible 'IncomeClass'...")
median_income = df['Income'].median()
df['IncomeClass'] = (df['Income'] > 50000).astype(int)  # 1 si >50K, 0 sinon

print(f"   Revenu médian: ${median_income:,.2f}")
print(f"   Seuil choisi: $50,000")

# Réponses aux questions
print("\n" + "-" * 80)
print("RÉPONSES AUX QUESTIONS:")
print("-" * 80)

# Nombre de classes
n_classes = df['IncomeClass'].nunique()
print(f"\n✓ Nombre de classes: {n_classes}")
print(f"  Classes: {df['IncomeClass'].unique()}")

# Nombre de caractéristiques
n_features = df.shape[1] - 1  # -1 pour exclure la cible
print(f"\n✓ Nombre de caractéristiques descriptives: {n_features}")

# Types de variables
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"\n✓ Types de variables:")
print(f"  - Variables numériques: {len(numeric_cols)}")
print(f"  - Variables catégorielles: {len(categorical_cols)}")

# Nombre d'instances
n_instances = df.shape[0]
print(f"\n✓ Nombre d'instances: {n_instances:,}")

# Distribution des classes
class_counts = df['IncomeClass'].value_counts()
print(f"\n✓ Distribution des classes:")
for classe, count in class_counts.items():
    percentage = (count / n_instances) * 100
    label = ">50K" if classe == 1 else "<=50K"
    print(f"  - Classe {classe} ({label}): {count:,} instances ({percentage:.2f}%)")

# Organisation des instances
print(f"\n✓ Organisation des instances:")
print(f"  Les données sont organisées par TractId (zone géographique)")
print(f"  Chaque ligne représente une zone de recensement")

# Visualisation de la distribution des classes
print("\n📊 Génération des visualisations...")
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Distribution des classes
ax1 = axes[0, 0]
class_counts.plot(kind='bar', ax=ax1, color=['#FF6B6B', '#4ECDC4'])
ax1.set_title('Distribution des Classes de Revenu', fontsize=14, fontweight='bold')
ax1.set_xlabel('Classe de Revenu', fontsize=12)
ax1.set_ylabel('Nombre d\'instances', fontsize=12)
ax1.set_xticklabels(['<=50K', '>50K'], rotation=0)
ax1.grid(alpha=0.3)
for i, v in enumerate(class_counts):
    ax1.text(i, v + 500, f'{v:,}', ha='center', va='bottom', fontweight='bold')

# 2. Distribution du revenu
ax2 = axes[0, 1]
df['Income'].hist(bins=50, ax=ax2, color='#95E1D3', edgecolor='black')
ax2.axvline(50000, color='red', linestyle='--', linewidth=2, label='Seuil 50K')
ax2.set_title('Distribution du Revenu', fontsize=14, fontweight='bold')
ax2.set_xlabel('Revenu ($)', fontsize=12)
ax2.set_ylabel('Fréquence', fontsize=12)
ax2.legend()
ax2.grid(alpha=0.3)

# 3. Box plot des revenus par classe
ax3 = axes[1, 0]
df.boxplot(column='Income', by='IncomeClass', ax=ax3)
ax3.set_title('Distribution du Revenu par Classe', fontsize=14, fontweight='bold')
ax3.set_xlabel('Classe de Revenu', fontsize=12)
ax3.set_ylabel('Revenu ($)', fontsize=12)
ax3.set_xticklabels(['<=50K', '>50K'])
plt.sca(ax3)
plt.xticks([1, 2], ['<=50K', '>50K'])

# 4. Corrélation revenu vs autres variables
ax4 = axes[1, 1]
corr_with_income = df[numeric_cols].corr()['Income'].sort_values(ascending=False)[1:11]
corr_with_income.plot(kind='barh', ax=ax4, color='#F38181')
ax4.set_title('Top 10 Corrélations avec le Revenu', fontsize=14, fontweight='bold')
ax4.set_xlabel('Corrélation', fontsize=12)
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('01_analyse_exploratoire.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 01_analyse_exploratoire.png")
plt.close()


# 2) Visualisations croisées et nuages de points
print("\n" + "-" * 80)
print("2. VISUALISATIONS CROISÉES (PAIRPLOT)")
print("-" * 80)

# Sélection de variables pertinentes pour le pairplot
selected_features = ['Income', 'IncomePerCap', 'Poverty', 'Professional', 
                     'Unemployment', 'TotalPop', 'IncomeClass']

print(f"\n📊 Création du pairplot avec {len(selected_features)-1} variables...")
pairplot_data = df[selected_features].sample(n=min(1000, len(df)), random_state=42)

g = sns.pairplot(pairplot_data, hue='IncomeClass', diag_kind='kde', 
                 palette={0: '#FF6B6B', 1: '#4ECDC4'},
                 plot_kws={'alpha': 0.6, 's': 30})
g.fig.suptitle('Nuages de Points - Variables Croisées', y=1.02, fontsize=16, fontweight='bold')
plt.savefig('02_pairplot.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 02_pairplot.png")
plt.close()

# Matrice de corrélation
print("\n📊 Création de la matrice de corrélation...")
fig, ax = plt.subplots(figsize=(14, 12))
numeric_features = ['Income', 'IncomePerCap', 'Poverty', 'ChildPoverty', 
                    'Professional', 'Service', 'Office', 'Unemployment', 
                    'TotalPop', 'Men', 'Women']
corr_matrix = df[numeric_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Matrice de Corrélation des Variables Numériques', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('03_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 03_correlation_matrix.png")
plt.close()


# ============================================================================
# SECTION 3 : PRÉPARATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("3. SÉPARATION ET PRÉPARATION DES DONNÉES")
print("=" * 80)

# Sélection des features pour la modélisation
feature_columns = ['TotalPop', 'Men', 'Women', 'Hispanic', 'White', 'Black', 
                   'Native', 'Asian', 'Pacific', 'IncomePerCap', 'Poverty', 
                   'ChildPoverty', 'Professional', 'Service', 'Office', 
                   'Construction', 'Production', 'Drive', 'Carpool', 'Transit', 
                   'Walk', 'WorkAtHome', 'MeanCommute', 'Employed', 'PrivateWork', 
                   'PublicWork', 'SelfEmployed', 'FamilyWork', 'Unemployment']

X = df[feature_columns]
y = df['IncomeClass']

# Gestion des valeurs manquantes
print(f"\n🔧 Gestion des valeurs manquantes...")
missing_before = X.isnull().sum().sum()
print(f"   Valeurs manquantes avant: {missing_before}")

X = X.fillna(X.median())

missing_after = X.isnull().sum().sum()
print(f"   Valeurs manquantes après: {missing_after}")

# Séparation train/test
print(f"\n✂️ Séparation des données (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Taille ensemble d'entraînement: {X_train.shape[0]:,} échantillons")
print(f"   Taille ensemble de test: {X_test.shape[0]:,} échantillons")

# Normalisation des données
print(f"\n⚖️ Normalisation des données (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("   ✓ Normalisation effectuée")


# ============================================================================
# SECTION 4 : APPRENTISSAGE ET TEST - KNN
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4 : APPRENTISSAGE AVEC K-NEAREST NEIGHBORS (KNN)")
print("=" * 80)

print("\n🤖 Entraînement du modèle KNN (k=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Scores
train_score_knn = knn.score(X_train_scaled, y_train)
test_score_knn = knn.score(X_test_scaled, y_test)

print(f"\n📊 Résultats KNN (k=5):")
print(f"   Score d'entraînement: {train_score_knn:.4f} ({train_score_knn*100:.2f}%)")
print(f"   Score de test: {test_score_knn:.4f} ({test_score_knn*100:.2f}%)")

# Matrice de confusion
y_pred_knn = knn.predict(X_test_scaled)
cm_knn = confusion_matrix(y_test, y_pred_knn)

print(f"\n📋 Matrice de confusion KNN:")
print(cm_knn)
print(f"\n   Observations:")
print(f"   - Vrais négatifs (<=50K correctement prédits): {cm_knn[0,0]:,}")
print(f"   - Faux positifs (<=50K prédits >50K): {cm_knn[0,1]:,}")
print(f"   - Faux négatifs (>50K prédits <=50K): {cm_knn[1,0]:,}")
print(f"   - Vrais positifs (>50K correctement prédits): {cm_knn[1,1]:,}")

# Visualisation
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ConfusionMatrixDisplay(cm_knn, display_labels=['<=50K', '>50K']).plot(
    cmap='Blues', ax=ax, values_format='d'
)
ax.set_title('Matrice de Confusion - KNN (k=5)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('04_confusion_matrix_knn.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 04_confusion_matrix_knn.png")
plt.close()


# 2) Étude de l'influence du paramètre k
print("\n" + "-" * 80)
print("2. ÉTUDE DE L'INFLUENCE DU PARAMÈTRE K")
print("-" * 80)

k_values = range(1, 31)
train_scores = []
test_scores = []

print(f"\n🔄 Test de k de 1 à 30...")
for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    train_scores.append(knn_temp.score(X_train_scaled, y_train))
    test_scores.append(knn_temp.score(X_test_scaled, y_test))

best_k = k_values[np.argmax(test_scores)]
best_test_score = max(test_scores)

print(f"\n✅ Meilleur k: {best_k}")
print(f"   Score de test associé: {best_test_score:.4f} ({best_test_score*100:.2f}%)")

# Visualisation
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(k_values, train_scores, 'o-', label='Score d\'entraînement', 
        linewidth=2, markersize=6, color='#4ECDC4')
ax.plot(k_values, test_scores, 's-', label='Score de test', 
        linewidth=2, markersize=6, color='#FF6B6B')
ax.axvline(best_k, color='green', linestyle='--', linewidth=2, 
           label=f'Meilleur k = {best_k}')
ax.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax.set_ylabel('Score de précision', fontsize=12)
ax.set_title('Influence du paramètre K sur les performances du KNN', 
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('05_knn_k_parameter.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 05_knn_k_parameter.png")
plt.close()


# 3) Comparaison avec d'autres modèles
print("\n" + "-" * 80)
print("3. COMPARAISON AVEC D'AUTRES MODÈLES")
print("-" * 80)

models = {
    'KNN (optimal)': KNeighborsClassifier(n_neighbors=best_k),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}
print(f"\n🔄 Entraînement et évaluation de {len(models)} modèles...")

for name, model in models.items():
    print(f"\n   → {name}...")
    model.fit(X_train_scaled, y_train)
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    results[name] = {'train': train_score, 'test': test_score, 'model': model}
    print(f"      Train: {train_score:.4f} | Test: {test_score:.4f}")

# Visualisation comparative
fig, ax = plt.subplots(figsize=(12, 6))
model_names = list(results.keys())
train_scores_comp = [results[name]['train'] for name in model_names]
test_scores_comp = [results[name]['test'] for name in model_names]

x = np.arange(len(model_names))
width = 0.35

bars1 = ax.bar(x - width/2, train_scores_comp, width, label='Score d\'entraînement', 
               color='#4ECDC4', alpha=0.8)
bars2 = ax.bar(x + width/2, test_scores_comp, width, label='Score de test', 
               color='#FF6B6B', alpha=0.8)

ax.set_xlabel('Modèles', fontsize=12)
ax.set_ylabel('Score de précision', fontsize=12)
ax.set_title('Comparaison des Performances des Modèles', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15, ha='right')
ax.legend(fontsize=11)
ax.grid(alpha=0.3, axis='y')

# Ajouter les valeurs sur les barres
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('06_models_comparison.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 06_models_comparison.png")
plt.close()


# 4) Sélection du modèle optimal
print("\n" + "-" * 80)
print("4. SÉLECTION DU MODÈLE OPTIMAL")
print("-" * 80)

best_model_name = max(results, key=lambda x: results[x]['test'])
best_model = results[best_model_name]['model']
best_model_test_score = results[best_model_name]['test']

print(f"\n🏆 MODÈLE OPTIMAL: {best_model_name}")
print(f"   Score de test: {best_model_test_score:.4f} ({best_model_test_score*100:.2f}%)")


# ============================================================================
# SECTION B : VALIDATION CROISÉE
# ============================================================================
print("\n" + "=" * 80)
print("SECTION B : VALIDATION CROISÉE - ARBRES DE DÉCISION")
print("=" * 80)

# 1) Préparation (déjà fait)
print("\n✓ Données déjà préparées dans la section précédente")

# 2) Meilleur classifieur constant
print("\n" + "-" * 80)
print("2. MEILLEUR CLASSIFIEUR CONSTANT")
print("-" * 80)

class_distribution = y_train.value_counts(normalize=True)
majority_class = class_distribution.idxmax()
constant_accuracy = class_distribution.max()

print(f"\n📊 Distribution des classes dans l'ensemble d'entraînement:")
for classe, proportion in class_distribution.items():
    label = ">50K" if classe == 1 else "<=50K"
    print(f"   Classe {classe} ({label}): {proportion:.4f} ({proportion*100:.2f}%)")

print(f"\n🎯 Meilleur classifieur constant:")
print(f"   Prédire toujours la classe: {majority_class} ({'<=50K' if majority_class == 0 else '>50K'})")
print(f"   Précision attendue: {constant_accuracy:.4f} ({constant_accuracy*100:.2f}%)")

# Erreur de test du classifieur constant
constant_pred = np.full(len(y_test), majority_class)
constant_test_accuracy = accuracy_score(y_test, constant_pred)
constant_test_error = 1 - constant_test_accuracy

print(f"\n   Erreur de test: {constant_test_error:.4f} ({constant_test_error*100:.2f}%)")
print(f"   → C'est le référentiel à battre!")


# 3) Construction et visualisation d'un arbre de décision
print("\n" + "-" * 80)
print("3. CONSTRUCTION D'UN ARBRE DE DÉCISION")
print("-" * 80)

print("\n🌳 Construction d'un arbre de décision (max_depth=5)...")
tree_simple = DecisionTreeClassifier(max_depth=5, random_state=42)
tree_simple.fit(X_train_scaled, y_train)

tree_train_score = tree_simple.score(X_train_scaled, y_train)
tree_test_score = tree_simple.score(X_test_scaled, y_test)
tree_test_error = 1 - tree_test_score

print(f"\n📊 Résultats de l'arbre de décision:")
print(f"   Score d'entraînement: {tree_train_score:.4f}")
print(f"   Score de test: {tree_test_score:.4f}")
print(f"   Erreur de test: {tree_test_error:.4f}")

# Visualisation de l'arbre
print("\n🎨 Visualisation de l'arbre de décision...")
fig, ax = plt.subplots(figsize=(20, 12))
plot_tree(tree_simple, filled=True, feature_names=feature_columns, 
          class_names=['<=50K', '>50K'], ax=ax, fontsize=10, rounded=True)
ax.set_title('Arbre de Décision (max_depth=5)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('07_decision_tree.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 07_decision_tree.png")
plt.close()


# Variation du paramètre max_depth
print("\n🔄 Étude de l'influence du paramètre max_depth...")
max_depths = range(1, 21)
tree_train_scores = []
tree_test_scores = []

for depth in max_depths:
    tree_temp = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree_temp.fit(X_train_scaled, y_train)
    tree_train_scores.append(tree_temp.score(X_train_scaled, y_train))
    tree_test_scores.append(tree_temp.score(X_test_scaled, y_test))

best_depth = max_depths[np.argmax(tree_test_scores)]
best_tree_score = max(tree_test_scores)

print(f"\n✅ Meilleure profondeur: {best_depth}")
print(f"   Score de test: {best_tree_score:.4f}")

# Visualisation
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(max_depths, tree_train_scores, 'o-', label='Score d\'entraînement', 
        linewidth=2, markersize=6, color='#4ECDC4')
ax.plot(max_depths, tree_test_scores, 's-', label='Score de test', 
        linewidth=2, markersize=6, color='#FF6B6B')
ax.axvline(best_depth, color='green', linestyle='--', linewidth=2,
           label=f'Meilleure profondeur = {best_depth}')
ax.set_xlabel('Profondeur maximale (max_depth)', fontsize=12)
ax.set_ylabel('Score de précision', fontsize=12)
ax.set_title('Influence du paramètre max_depth sur l\'Arbre de Décision', 
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('08_tree_max_depth.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 08_tree_max_depth.png")
plt.close()


# 4) Validation croisée avec GridSearchCV
print("\n" + "-" * 80)
print("4. VALIDATION CROISÉE - GridSearchCV")
print("-" * 80)

print("\n🔍 Recherche des meilleurs hyperparamètres avec GridSearchCV...")
param_grid = {
    'max_depth': [5, 10, 15, 20, 25, None],
    'criterion': ['gini', 'entropy'],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("   (Cela peut prendre quelques minutes...)")
grid_search.fit(X_train_scaled, y_train)

print(f"\n✅ Recherche terminée!")
print(f"\n🏆 Meilleurs paramètres trouvés:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"\n📊 Meilleur score de validation croisée: {grid_search.best_score_:.4f}")

# Test du meilleur modèle
best_tree = grid_search.best_estimator_
best_tree_test_score = best_tree.score(X_test_scaled, y_test)
print(f"   Score de test: {best_tree_test_score:.4f}")


# 5) Visualisation des résultats de GridSearch
print("\n🎨 Visualisation des résultats de GridSearchCV...")
cv_results = pd.DataFrame(grid_search.cv_results_)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Graphique 1: max_depth vs score
ax1 = axes[0, 0]
depth_scores = cv_results.groupby('param_max_depth')['mean_test_score'].mean()
depth_scores = depth_scores.sort_index()
depth_scores.plot(kind='bar', ax=ax1, color='#4ECDC4')
ax1.set_title('Performance moyenne par max_depth', fontsize=12, fontweight='bold')
ax1.set_xlabel('max_depth')
ax1.set_ylabel('Score moyen')
ax1.grid(alpha=0.3)
ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45)

# Graphique 2: criterion vs score
ax2 = axes[0, 1]
criterion_scores = cv_results.groupby('param_criterion')['mean_test_score'].mean()
criterion_scores.plot(kind='bar', ax=ax2, color='#FF6B6B')
ax2.set_title('Performance moyenne par criterion', fontsize=12, fontweight='bold')
ax2.set_xlabel('Criterion')
ax2.set_ylabel('Score moyen')
ax2.grid(alpha=0.3)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)

# Graphique 3: min_samples_split vs score
ax3 = axes[1, 0]
split_scores = cv_results.groupby('param_min_samples_split')['mean_test_score'].mean()
split_scores.plot(kind='bar', ax=ax3, color='#95E1D3')
ax3.set_title('Performance moyenne par min_samples_split', fontsize=12, fontweight='bold')
ax3.set_xlabel('min_samples_split')
ax3.set_ylabel('Score moyen')
ax3.grid(alpha=0.3)
ax3.set_xticklabels(ax3.get_xticklabels(), rotation=0)

# Graphique 4: min_samples_leaf vs score
ax4 = axes[1, 1]
leaf_scores = cv_results.groupby('param_min_samples_leaf')['mean_test_score'].mean()
leaf_scores.plot(kind='bar', ax=ax4, color='#F38181')
ax4.set_title('Performance moyenne par min_samples_leaf', fontsize=12, fontweight='bold')
ax4.set_xlabel('min_samples_leaf')
ax4.set_ylabel('Score moyen')
ax4.grid(alpha=0.3)
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('09_grid_search_results.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 09_grid_search_results.png")
plt.close()


# ============================================================================
# SECTION C : BAGGING ET RANDOM FOREST
# ============================================================================
print("\n" + "=" * 80)
print("SECTION C : BAGGING ET RANDOM FOREST")
print("=" * 80)

# 1) Bagging avec RandomForestClassifier
print("\n" + "-" * 80)
print("1. BAGGING (avec max_features='auto' = tous les features)")
print("-" * 80)

print("\n💡 Pour faire du Bagging avec RandomForestClassifier:")
print("   → Utiliser max_features=n_features (ou 'auto')")
print("   → Cela signifie considérer TOUTES les variables à chaque split")
print("   → Équivalent au Bagging classique d'arbres de décision")

# Test avec différentes valeurs de B (n_estimators)
B_values = [10, 25, 50, 100, 200, 300]
bagging_results = {'B': [], 'train_score': [], 'test_score': [], 'oob_score': []}

print(f"\n🔄 Test du Bagging avec différentes valeurs de B...")
for B in B_values:
    print(f"   → B = {B}...")
    bagging = RandomForestClassifier(
        n_estimators=B,
        max_features=X_train.shape[1],  # Utiliser tous les features = Bagging
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    bagging.fit(X_train_scaled, y_train)
    
    bagging_results['B'].append(B)
    bagging_results['train_score'].append(bagging.score(X_train_scaled, y_train))
    bagging_results['test_score'].append(bagging.score(X_test_scaled, y_test))
    bagging_results['oob_score'].append(bagging.oob_score_)

# Affichage des résultats
print(f"\n📊 Résultats du Bagging:")
bagging_df = pd.DataFrame(bagging_results)
print(bagging_df.to_string(index=False))

print(f"\n💬 Observations:")
print(f"   - Complexité: augmente linéairement avec B")
print(f"   - Performance: amélioration rapide puis plateau")
print(f"   - Meilleur B: {bagging_df.loc[bagging_df['test_score'].idxmax(), 'B']:.0f}")

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Graphique 1: Performance vs B
ax1 = axes[0]
ax1.plot(bagging_results['B'], bagging_results['train_score'], 'o-', 
         label='Train', linewidth=2, markersize=8, color='#4ECDC4')
ax1.plot(bagging_results['B'], bagging_results['test_score'], 's-', 
         label='Test', linewidth=2, markersize=8, color='#FF6B6B')
ax1.plot(bagging_results['B'], bagging_results['oob_score'], '^-', 
         label='OOB', linewidth=2, markersize=8, color='#95E1D3')
ax1.set_xlabel('Nombre d\'arbres (B)', fontsize=12)
ax1.set_ylabel('Score de précision', fontsize=12)
ax1.set_title('Performance du Bagging vs Nombre d\'Arbres', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(alpha=0.3)

# Graphique 2: Temps vs performance
ax2 = axes[1]
ax2.scatter(bagging_results['B'], bagging_results['test_score'], 
            s=200, alpha=0.6, color='#FF6B6B', edgecolors='black', linewidth=2)
for i, b in enumerate(bagging_results['B']):
    ax2.annotate(f'B={b}', (b, bagging_results['test_score'][i]), 
                 xytext=(5, 5), textcoords='offset points', fontsize=10)
ax2.set_xlabel('Nombre d\'arbres (B)', fontsize=12)
ax2.set_ylabel('Score de test', fontsize=12)
ax2.set_title('Trade-off Complexité vs Performance', fontsize=14, fontweight='bold')
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('10_bagging_results.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 10_bagging_results.png")
plt.close()


# 2) Random Forest avec sélection de p
print("\n" + "-" * 80)
print("2. RANDOM FOREST (avec sélection de p features)")
print("-" * 80)

# Choisir une valeur de p et construire une Random Forest
p = int(np.sqrt(X_train.shape[1]))  # Valeur classique: sqrt(n_features)
print(f"\n🌲 Construction d'une Random Forest avec p = {p} (sqrt({X_train.shape[1]}))...")

rf = RandomForestClassifier(
    n_estimators=100,
    max_features=p,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_scaled, y_train)

rf_train_score = rf.score(X_train_scaled, y_train)
rf_test_score = rf.score(X_test_scaled, y_test)
rf_oob_score = rf.oob_score_

print(f"\n📊 Résultats de la Random Forest:")
print(f"   Score d'entraînement: {rf_train_score:.4f}")
print(f"   Score de test: {rf_test_score:.4f}")
print(f"   Score OOB: {rf_oob_score:.4f}")

print(f"\n💬 Comparaison OOB vs Test:")
diff = abs(rf_oob_score - rf_test_score)
print(f"   Différence: {diff:.4f}")
if diff < 0.01:
    print(f"   → Le score OOB est une excellente estimation du score de test!")
else:
    print(f"   → Le score OOB est proche du score de test.")


# 3) Validation croisée sur le paramètre p
print("\n" + "-" * 80)
print("3. OPTIMISATION DU PARAMÈTRE p (max_features)")
print("-" * 80)

print(f"\n🔍 Recherche du meilleur p avec GridSearchCV...")
print(f"   B fixé à: 100")

# Grille de paramètres pour p
p_values = [1, 2, 3, 5, 10, 15, 20, X_train.shape[1]]
param_grid_rf = {'max_features': p_values}

grid_search_rf = GridSearchCV(
    RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=-1),
    param_grid_rf,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search_rf.fit(X_train_scaled, y_train)

print(f"\n✅ Meilleur p trouvé: {grid_search_rf.best_params_['max_features']}")
print(f"   Score de validation croisée: {grid_search_rf.best_score_:.4f}")

best_rf = grid_search_rf.best_estimator_
best_rf_test_score = best_rf.score(X_test_scaled, y_test)
best_rf_oob_score = best_rf.oob_score_

print(f"   Score de test: {best_rf_test_score:.4f}")
print(f"   Score OOB: {best_rf_oob_score:.4f}")

# Visualisation des résultats
cv_results_rf = pd.DataFrame(grid_search_rf.cv_results_)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(cv_results_rf['param_max_features'], cv_results_rf['mean_test_score'], 
        'o-', linewidth=2, markersize=10, color='#4ECDC4', label='Score moyen CV')
ax.fill_between(cv_results_rf['param_max_features'], 
                cv_results_rf['mean_test_score'] - cv_results_rf['std_test_score'],
                cv_results_rf['mean_test_score'] + cv_results_rf['std_test_score'],
                alpha=0.3, color='#4ECDC4', label='±1 std')
ax.axvline(grid_search_rf.best_params_['max_features'], color='red', 
           linestyle='--', linewidth=2, label=f'Meilleur p = {grid_search_rf.best_params_["max_features"]}')
ax.set_xlabel('Nombre de features considérés (p)', fontsize=12)
ax.set_ylabel('Score de précision', fontsize=12)
ax.set_title('Optimisation du paramètre p pour Random Forest', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('11_random_forest_p_optimization.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 11_random_forest_p_optimization.png")
plt.close()


# ============================================================================
# SECTION D : BOOSTING
# ============================================================================
print("\n" + "=" * 80)
print("SECTION D : GRADIENT BOOSTING")
print("=" * 80)

# a) Identification des paramètres cruciaux
print("\n" + "-" * 80)
print("a) PARAMÈTRES CRUCIAUX DU GRADIENT BOOSTING")
print("-" * 80)

print("\n📚 Paramètres principaux:")
print("   1. n_estimators (B): Nombre d'arbres à agréger")
print("   2. learning_rate (λ): Taux d'apprentissage (shrinkage)")
print("   3. max_depth (p): Profondeur maximale des arbres (interaction)")
print("   4. subsample: Fraction des échantillons pour chaque arbre")
print("   5. min_samples_split: Nombre min d'échantillons pour split")
print("   6. min_samples_leaf: Nombre min d'échantillons par feuille")

print("\n💡 Pour simuler AdaBoost avec GradientBoostingClassifier:")
print("   → loss='exponential' (au lieu de 'log_loss' par défaut)")
print("   → learning_rate=1.0")
print("   → max_depth=1 (souches)")


# b) Early stopping pour sélectionner B
print("\n" + "-" * 80)
print("b) SÉLECTION DE B AVEC EARLY STOPPING")
print("-" * 80)

print("\n🛑 Utilisation de l'early stopping...")
print("   Paramètres fixés: learning_rate=0.1, max_depth=3")

gb_early = GradientBoostingClassifier(
    n_estimators=500,  # Maximum d'arbres
    learning_rate=0.1,
    max_depth=3,
    validation_fraction=0.2,
    n_iter_no_change=10,
    random_state=42,
    verbose=0
)

gb_early.fit(X_train_scaled, y_train)

optimal_B = gb_early.n_estimators_
print(f"\n✅ Nombre optimal d'arbres (B): {optimal_B}")
print(f"   (Déterminé par early stopping)")

gb_early_test_score = gb_early.score(X_test_scaled, y_test)
print(f"   Score de test: {gb_early_test_score:.4f}")

# Visualisation de la convergence
train_score_evolution = gb_early.train_score_
valid_score_evolution = 1 - gb_early.train_score_  # Approximation

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(range(1, len(train_score_evolution) + 1), train_score_evolution, 
        label='Score d\'entraînement', linewidth=2, color='#4ECDC4')
ax.axvline(optimal_B, color='red', linestyle='--', linewidth=2, 
           label=f'Early stopping (B={optimal_B})')
ax.set_xlabel('Nombre d\'itérations (arbres)', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Convergence du Gradient Boosting avec Early Stopping', 
             fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('12_gradient_boosting_early_stopping.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 12_gradient_boosting_early_stopping.png")
plt.close()


# c) Optimisation complète du Gradient Boosting
print("\n" + "-" * 80)
print("c) OPTIMISATION COMPLÈTE DU GRADIENT BOOSTING")
print("-" * 80)

print("\n🔍 Recherche des meilleurs hyperparamètres...")
param_grid_gb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 1.0]
}

grid_search_gb = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid_gb,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("   (Cela peut prendre plusieurs minutes...)")
grid_search_gb.fit(X_train_scaled, y_train)

print(f"\n✅ Meilleurs paramètres trouvés:")
for param, value in grid_search_gb.best_params_.items():
    print(f"   {param}: {value}")

print(f"\n📊 Meilleur score de validation croisée: {grid_search_gb.best_score_:.4f}")

best_gb = grid_search_gb.best_estimator_
best_gb_train_score = best_gb.score(X_train_scaled, y_train)
best_gb_test_score = best_gb.score(X_test_scaled, y_test)

print(f"   Score d'entraînement: {best_gb_train_score:.4f}")
print(f"   Score de test: {best_gb_test_score:.4f}")


# Comparaison des trois méthodes optimisées
print("\n" + "-" * 80)
print("COMPARAISON: Arbre, Random Forest, Gradient Boosting")
print("-" * 80)

comparison_results = {
    'Modèle': ['Arbre de Décision', 'Random Forest', 'Gradient Boosting'],
    'Score Train': [
        best_tree.score(X_train_scaled, y_train),
        best_rf.score(X_train_scaled, y_train),
        best_gb_train_score
    ],
    'Score Test': [
        best_tree_test_score,
        best_rf_test_score,
        best_gb_test_score
    ]
}

comparison_df = pd.DataFrame(comparison_results)
print(f"\n📊 Tableau comparatif:")
print(comparison_df.to_string(index=False))

# Visualisation comparative
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(comparison_df))
width = 0.35

bars1 = ax.bar(x - width/2, comparison_df['Score Train'], width, 
               label='Score Train', color='#4ECDC4', alpha=0.8)
bars2 = ax.bar(x + width/2, comparison_df['Score Test'], width, 
               label='Score Test', color='#FF6B6B', alpha=0.8)

ax.set_xlabel('Modèles optimisés', fontsize=12)
ax.set_ylabel('Score de précision', fontsize=12)
ax.set_title('Comparaison des Méthodes d\'Ensemble Optimisées', 
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(comparison_df['Modèle'])
ax.legend(fontsize=11)
ax.grid(alpha=0.3, axis='y')

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('13_ensemble_comparison.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 13_ensemble_comparison.png")
plt.close()


# ============================================================================
# SECTION E : SÉLECTION DE VARIABLES
# ============================================================================
print("\n" + "=" * 80)
print("SECTION E : SÉLECTION DE VARIABLES (FEATURE IMPORTANCE)")
print("=" * 80)

print("\n📊 Calcul de l'importance des variables pour chaque modèle...")

# Récupération des importances
tree_importances = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': best_tree.feature_importances_
}).sort_values('Importance', ascending=False)

rf_importances = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': best_rf.feature_importances_
}).sort_values('Importance', ascending=False)

gb_importances = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': best_gb.feature_importances_
}).sort_values('Importance', ascending=False)

# Affichage des top 10 features pour chaque modèle
print("\n" + "-" * 80)
print("TOP 10 VARIABLES IMPORTANTES PAR MODÈLE")
print("-" * 80)

print("\n🌳 Arbre de Décision:")
print(tree_importances.head(10).to_string(index=False))

print("\n🌲 Random Forest:")
print(rf_importances.head(10).to_string(index=False))

print("\n🚀 Gradient Boosting:")
print(gb_importances.head(10).to_string(index=False))

# Visualisation
fig, axes = plt.subplots(3, 1, figsize=(14, 16))

# Arbre de Décision
ax1 = axes[0]
tree_importances.head(15).plot(x='Feature', y='Importance', kind='barh', 
                                ax=ax1, color='#4ECDC4', legend=False)
ax1.set_title('Top 15 Features - Arbre de Décision', fontsize=14, fontweight='bold')
ax1.set_xlabel('Importance', fontsize=12)
ax1.set_ylabel('')
ax1.invert_yaxis()
ax1.grid(alpha=0.3, axis='x')

# Random Forest
ax2 = axes[1]
rf_importances.head(15).plot(x='Feature', y='Importance', kind='barh', 
                              ax=ax2, color='#FF6B6B', legend=False)
ax2.set_title('Top 15 Features - Random Forest', fontsize=14, fontweight='bold')
ax2.set_xlabel('Importance', fontsize=12)
ax2.set_ylabel('')
ax2.invert_yaxis()
ax2.grid(alpha=0.3, axis='x')

# Gradient Boosting
ax3 = axes[2]
gb_importances.head(15).plot(x='Feature', y='Importance', kind='barh', 
                              ax=ax3, color='#95E1D3', legend=False)
ax3.set_title('Top 15 Features - Gradient Boosting', fontsize=14, fontweight='bold')
ax3.set_xlabel('Importance', fontsize=12)
ax3.set_ylabel('')
ax3.invert_yaxis()
ax3.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('14_feature_importances.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 14_feature_importances.png")
plt.close()

# Comparaison des features communes
print("\n" + "-" * 80)
print("FEATURES COMMUNES DANS LE TOP 10")
print("-" * 80)

top10_tree = set(tree_importances.head(10)['Feature'])
top10_rf = set(rf_importances.head(10)['Feature'])
top10_gb = set(gb_importances.head(10)['Feature'])

common_all = top10_tree & top10_rf & top10_gb
common_tree_rf = top10_tree & top10_rf
common_tree_gb = top10_tree & top10_gb
common_rf_gb = top10_rf & top10_gb

print(f"\n✓ Features communes aux 3 modèles: {len(common_all)}")
if common_all:
    for feat in common_all:
        print(f"   - {feat}")

print(f"\n✓ Features communes à Arbre et RF: {len(common_tree_rf)}")
print(f"✓ Features communes à Arbre et GB: {len(common_tree_gb)}")
print(f"✓ Features communes à RF et GB: {len(common_rf_gb)}")


# ============================================================================
# SECTION F : COURBES ROC ET AUC
# ============================================================================
print("\n" + "=" * 80)
print("SECTION F : ÉVALUATION - COURBES ROC")
print("=" * 80)

# 1) Prédiction des scores
print("\n" + "-" * 80)
print("1. PRÉDICTION DES SCORES DE PROBABILITÉ")
print("-" * 80)

print("\n📊 Génération des probabilités prédites...")
print("   Pour Random Forest et Gradient Boosting:")
print("   → Méthode: predict_proba()")
print("   → Retourne: [P(classe 0), P(classe 1)]")
print("   → On utilise P(classe 1) comme score")

# Prédiction des probabilités
y_proba_tree = best_tree.predict_proba(X_test_scaled)[:, 1]
y_proba_rf = best_rf.predict_proba(X_test_scaled)[:, 1]
y_proba_gb = best_gb.predict_proba(X_test_scaled)[:, 1]

print("   ✓ Probabilités calculées pour les 3 modèles")


# 2) Tracé des courbes ROC
print("\n" + "-" * 80)
print("2. COURBES ROC")
print("-" * 80)

print("\n📈 Calcul des courbes ROC...")

# Calcul des courbes ROC
fpr_tree, tpr_tree, _ = roc_curve(y_test, y_proba_tree)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
fpr_gb, tpr_gb, _ = roc_curve(y_test, y_proba_gb)

# Calcul de l'AUC
auc_tree = roc_auc_score(y_test, y_proba_tree)
auc_rf = roc_auc_score(y_test, y_proba_rf)
auc_gb = roc_auc_score(y_test, y_proba_gb)

print(f"\n✅ Courbes ROC calculées")

# Visualisation
fig, ax = plt.subplots(figsize=(10, 8))

ax.plot(fpr_tree, tpr_tree, linewidth=2, label=f'Arbre de Décision (AUC = {auc_tree:.4f})', 
        color='#4ECDC4')
ax.plot(fpr_rf, tpr_rf, linewidth=2, label=f'Random Forest (AUC = {auc_rf:.4f})', 
        color='#FF6B6B')
ax.plot(fpr_gb, tpr_gb, linewidth=2, label=f'Gradient Boosting (AUC = {auc_gb:.4f})', 
        color='#95E1D3')
ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Aléatoire (AUC = 0.5000)', 
        alpha=0.5)

ax.set_xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
ax.set_ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
ax.set_title('Courbes ROC - Comparaison des Modèles', fontsize=14, fontweight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.grid(alpha=0.3)
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.01])

plt.tight_layout()
plt.savefig('15_roc_curves.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 15_roc_curves.png")
plt.close()


# 3) Calcul de l'AUC
print("\n" + "-" * 80)
print("3. SCORES AUC (AREA UNDER CURVE)")
print("-" * 80)

print(f"\n📊 Scores AUC pour chaque modèle:")
print(f"   Arbre de Décision: {auc_tree:.4f}")
print(f"   Random Forest: {auc_rf:.4f}")
print(f"   Gradient Boosting: {auc_gb:.4f}")

auc_results = pd.DataFrame({
    'Modèle': ['Arbre de Décision', 'Random Forest', 'Gradient Boosting'],
    'AUC': [auc_tree, auc_rf, auc_gb]
}).sort_values('AUC', ascending=False)

print(f"\n🏆 Classement par AUC:")
print(auc_results.to_string(index=False))

# Visualisation des AUC
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(auc_results['Modèle'], auc_results['AUC'], 
              color=['#FFD700', '#C0C0C0', '#CD7F32'], alpha=0.8, edgecolor='black', linewidth=2)

ax.set_ylabel('Score AUC', fontsize=12)
ax.set_title('Comparaison des Scores AUC', fontsize=14, fontweight='bold')
ax.set_ylim([0.5, 1.0])
ax.grid(alpha=0.3, axis='y')
ax.axhline(0.5, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Aléatoire')

for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.legend()
plt.tight_layout()
plt.savefig('16_auc_comparison.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 16_auc_comparison.png")
plt.close()


# ============================================================================
# SÉLECTION ET SAUVEGARDE DU MEILLEUR MODÈLE
# ============================================================================
print("\n" + "=" * 80)
print("SÉLECTION ET SAUVEGARDE DU MEILLEUR MODÈLE")
print("=" * 80)

# Détermination du meilleur modèle basé sur l'AUC
best_model_name_final = auc_results.iloc[0]['Modèle']
best_auc = auc_results.iloc[0]['AUC']

if best_model_name_final == 'Arbre de Décision':
    best_model_final = best_tree
    best_score_final = best_tree_test_score
elif best_model_name_final == 'Random Forest':
    best_model_final = best_rf
    best_score_final = best_rf_test_score
else:
    best_model_final = best_gb
    best_score_final = best_gb_test_score

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name_final}")
print(f"   Score de test: {best_score_final:.4f}")
print(f"   Score AUC: {best_auc:.4f}")

# Sauvegarde du modèle
model_filename = 'census.pkl'
print(f"\n💾 Sauvegarde du modèle dans '{model_filename}'...")

with open(model_filename, 'wb') as f:
    pickle.dump(best_model_final, f)

# Sauvegarde aussi du scaler
scaler_filename = 'scaler_census.pkl'
with open(scaler_filename, 'wb') as f:
    pickle.dump(scaler, f)

print(f"   ✓ Modèle sauvegardé: {model_filename}")
print(f"   ✓ Scaler sauvegardé: {scaler_filename}")

# Rapport final détaillé
print("\n" + "=" * 80)
print("RAPPORT FINAL - PARTIE 1")
print("=" * 80)

y_pred_final = best_model_final.predict(X_test_scaled)
report = classification_report(y_test, y_pred_final, 
                               target_names=['<=50K', '>50K'])

print("\n📋 Rapport de classification complet:")
print(report)

# Matrice de confusion finale
cm_final = confusion_matrix(y_test, y_pred_final)
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay(cm_final, display_labels=['<=50K', '>50K']).plot(
    cmap='YlGnBu', ax=ax, values_format='d'
)
ax.set_title(f'Matrice de Confusion Finale - {best_model_name_final}', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('17_final_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 17_final_confusion_matrix.png")
plt.close()


# Résumé des fichiers générés
print("\n" + "=" * 80)
print("FICHIERS GÉNÉRÉS")
print("=" * 80)

print("\n📁 Graphiques créés:")
graphique_files = [
    '01_analyse_exploratoire.png',
    '02_pairplot.png',
    '03_correlation_matrix.png',
    '04_confusion_matrix_knn.png',
    '05_knn_k_parameter.png',
    '06_models_comparison.png',
    '07_decision_tree.png',
    '08_tree_max_depth.png',
    '09_grid_search_results.png',
    '10_bagging_results.png',
    '11_random_forest_p_optimization.png',
    '12_gradient_boosting_early_stopping.png',
    '13_ensemble_comparison.png',
    '14_feature_importances.png',
    '15_roc_curves.png',
    '16_auc_comparison.png',
    '17_final_confusion_matrix.png'
]

for i, filename in enumerate(graphique_files, 1):
    print(f"   {i:2d}. {filename}")

print("\n📁 Modèles sauvegardés:")
print(f"   1. {model_filename}")
print(f"   2. {scaler_filename}")

print("\n" + "=" * 80)
print("✅ PARTIE 1 TERMINÉE AVEC SUCCÈS!")
print("=" * 80)
print(f"\nTemps d'exécution: {datetime.now()}")
print("\n" + "=" * 80)
