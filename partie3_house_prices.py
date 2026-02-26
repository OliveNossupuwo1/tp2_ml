"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    TP2 - PARTIE 3 : HOUSE PRICES                             ║
║              Prédiction des Prix Immobiliers (Régression)                    ║
║                                                                              ║
║  Auteur: Étudiant Licence MTQ 3ème année                                    ║
║  Date: 2025-2026                                                             ║
║  Dataset: California Housing (20,640 maisons)                               ║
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
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor,
    ExtraTreesRegressor
)
from sklearn.linear_model import (
    LinearRegression, 
    Ridge, 
    Lasso, 
    ElasticNet
)
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    r2_score
)

warnings.filterwarnings('ignore')

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print(" " * 15 + "PARTIE 3 : PRÉDICTION DES PRIX IMMOBILIERS")
print("=" * 80)
print()


# ============================================================================
# CHARGEMENT DES DONNÉES - CALIFORNIA HOUSING
# ============================================================================
print("\n" + "=" * 80)
print("CHARGEMENT DES DONNÉES - CALIFORNIA HOUSING")
print("=" * 80)

print("\n📊 Chargement du dataset California Housing...")
print("   (Dataset intégré à scikit-learn - 20,640 maisons)")

# Chargement des données
california = fetch_california_housing()
df = pd.DataFrame(california.data, columns=california.feature_names)
df['Price'] = california.target * 100000  # Convertir en dollars

print("\n✅ Dataset chargé avec succès!")
print(f"   Dimensions: {df.shape[0]} lignes × {df.shape[1]} colonnes")

print("\n📋 Description des variables:")
print("   - MedInc: Revenu médian dans le quartier (en 10,000$)")
print("   - HouseAge: Âge médian des maisons")
print("   - AveRooms: Nombre moyen de pièces par logement")
print("   - AveBedrms: Nombre moyen de chambres par logement")
print("   - Population: Population du quartier")
print("   - AveOccup: Occupation moyenne (personnes par logement)")
print("   - Latitude: Latitude du quartier")
print("   - Longitude: Longitude du quartier")
print("   - Price: Prix médian des maisons (cible, en $)")


# ============================================================================
# EXPLORATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("EXPLORATION DES DONNÉES")
print("=" * 80)

print("\n📋 Aperçu des premières lignes:")
print(df.head(10))

print("\n📊 Informations générales:")
print(df.info())

print("\n📈 Statistiques descriptives:")
print(df.describe())

print("\n🔍 Vérification des valeurs manquantes:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("   ✅ Aucune valeur manquante détectée!")
else:
    print(missing[missing > 0])


# ============================================================================
# VISUALISATIONS EXPLORATOIRES
# ============================================================================
print("\n" + "=" * 80)
print("VISUALISATIONS EXPLORATOIRES")
print("=" * 80)

print("\n📊 Création des visualisations exploratoires...")

# Figure 1: Vue d'ensemble
fig, axes = plt.subplots(3, 3, figsize=(18, 15))

# 1. Distribution du prix
ax1 = axes[0, 0]
df['Price'].hist(bins=50, ax=ax1, color='#4ECDC4', edgecolor='black')
ax1.set_title('Distribution des Prix des Maisons', fontsize=12, fontweight='bold')
ax1.set_xlabel('Prix ($)')
ax1.set_ylabel('Fréquence')
ax1.axvline(df['Price'].mean(), color='red', linestyle='--', linewidth=2, 
            label=f'Moyenne: ${df["Price"].mean():,.0f}')
ax1.axvline(df['Price'].median(), color='green', linestyle='--', linewidth=2,
            label=f'Médiane: ${df["Price"].median():,.0f}')
ax1.legend()
ax1.grid(alpha=0.3)

# 2. Prix vs Revenu médian
ax2 = axes[0, 1]
ax2.scatter(df['MedInc'], df['Price'], alpha=0.3, s=10, c='#FF6B6B')
ax2.set_title('Prix vs Revenu Médian', fontsize=12, fontweight='bold')
ax2.set_xlabel('Revenu Médian (×10,000$)')
ax2.set_ylabel('Prix ($)')
ax2.grid(alpha=0.3)

# 3. Prix vs Âge de la maison
ax3 = axes[0, 2]
ax3.scatter(df['HouseAge'], df['Price'], alpha=0.3, s=10, c='#95E1D3')
ax3.set_title('Prix vs Âge de la Maison', fontsize=12, fontweight='bold')
ax3.set_xlabel('Âge (années)')
ax3.set_ylabel('Prix ($)')
ax3.grid(alpha=0.3)

# 4. Prix vs Nombre moyen de pièces
ax4 = axes[1, 0]
ax4.scatter(df['AveRooms'], df['Price'], alpha=0.3, s=10, c='#F38181')
ax4.set_title('Prix vs Nombre Moyen de Pièces', fontsize=12, fontweight='bold')
ax4.set_xlabel('Nombre moyen de pièces')
ax4.set_ylabel('Prix ($)')
ax4.set_xlim(0, 15)  # Limiter pour meilleure visibilité
ax4.grid(alpha=0.3)

# 5. Prix vs Population
ax5 = axes[1, 1]
ax5.scatter(df['Population'], df['Price'], alpha=0.3, s=10, c='#FFB6B9')
ax5.set_title('Prix vs Population du Quartier', fontsize=12, fontweight='bold')
ax5.set_xlabel('Population')
ax5.set_ylabel('Prix ($)')
ax5.grid(alpha=0.3)

# 6. Carte géographique des prix
ax6 = axes[1, 2]
scatter = ax6.scatter(df['Longitude'], df['Latitude'], 
                     c=df['Price'], cmap='coolwarm', 
                     alpha=0.4, s=5)
ax6.set_title('Carte Géographique des Prix', fontsize=12, fontweight='bold')
ax6.set_xlabel('Longitude')
ax6.set_ylabel('Latitude')
plt.colorbar(scatter, ax=ax6, label='Prix ($)')

# 7. Box plot du prix
ax7 = axes[2, 0]
ax7.boxplot(df['Price'], vert=True)
ax7.set_title('Box Plot des Prix', fontsize=12, fontweight='bold')
ax7.set_ylabel('Prix ($)')
ax7.grid(alpha=0.3, axis='y')

# 8. Distribution du revenu médian
ax8 = axes[2, 1]
df['MedInc'].hist(bins=50, ax=ax8, color='#95E1D3', edgecolor='black')
ax8.set_title('Distribution du Revenu Médian', fontsize=12, fontweight='bold')
ax8.set_xlabel('Revenu Médian (×10,000$)')
ax8.set_ylabel('Fréquence')
ax8.grid(alpha=0.3)

# 9. Corrélation avec le prix
ax9 = axes[2, 2]
correlations = df.corr()['Price'].sort_values(ascending=True)[:-1]
correlations.plot(kind='barh', ax=ax9, color='#4ECDC4')
ax9.set_title('Corrélations avec le Prix', fontsize=12, fontweight='bold')
ax9.set_xlabel('Corrélation')
ax9.axvline(0, color='black', linewidth=1)
ax9.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('partie3_01_exploration.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: partie3_01_exploration.png")
plt.close()

# Matrice de corrélation complète
print("\n📊 Création de la matrice de corrélation...")
fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Matrice de Corrélation - California Housing', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('partie3_02_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: partie3_02_correlation_matrix.png")
plt.close()


# ============================================================================
# PRÉPARATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("PRÉPARATION DES DONNÉES")
print("=" * 80)

# Séparation features et cible
feature_columns = [col for col in df.columns if col != 'Price']
X = df[feature_columns]
y = df['Price']

print(f"\n✓ Features sélectionnées: {len(feature_columns)}")
for feat in feature_columns:
    print(f"   - {feat}")

print(f"\n✓ Variable cible: Price")
print(f"   Moyenne: ${y.mean():,.2f}")
print(f"   Médiane: ${y.median():,.2f}")
print(f"   Min: ${y.min():,.2f}")
print(f"   Max: ${y.max():,.2f}")
print(f"   Écart-type: ${y.std():,.2f}")

# Séparation train/test
print(f"\n✂️ Séparation des données (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   Taille ensemble d'entraînement: {X_train.shape[0]:,} échantillons")
print(f"   Taille ensemble de test: {X_test.shape[0]:,} échantillons")

# Normalisation
print(f"\n⚖️ Normalisation des données (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("   ✓ Normalisation effectuée")


# ============================================================================
# ENTRAÎNEMENT DES MODÈLES
# ============================================================================
print("\n" + "=" * 80)
print("ENTRAÎNEMENT DES MODÈLES DE RÉGRESSION")
print("=" * 80)

print("\n🤖 Entraînement de 10 algorithmes de régression...")

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=1.0),
    'ElasticNet': ElasticNet(alpha=1.0),
    'KNN': KNeighborsRegressor(n_neighbors=5),
    'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Extra Trees': ExtraTreesRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf', C=100, gamma='scale')
}

results = {}
print(f"\n   Entraînement en cours...")

for i, (name, model) in enumerate(models.items(), 1):
    print(f"   {i}/{len(models)} → {name}...")
    
    model.fit(X_train_scaled, y_train)
    
    # Prédictions
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)
    
    # Métriques
    results[name] = {
        'MAE_train': mean_absolute_error(y_train, y_pred_train),
        'MAE_test': mean_absolute_error(y_test, y_pred_test),
        'MSE_train': mean_squared_error(y_train, y_pred_train),
        'MSE_test': mean_squared_error(y_test, y_pred_test),
        'RMSE_train': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'RMSE_test': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'R2_train': r2_score(y_train, y_pred_train),
        'R2_test': r2_score(y_test, y_pred_test),
        'model': model
    }

print("\n✅ Entraînement terminé!")


# ============================================================================
# COMPARAISON DES RÉSULTATS
# ============================================================================
print("\n" + "=" * 80)
print("COMPARAISON DES PERFORMANCES")
print("=" * 80)

# Création du DataFrame de résultats
results_df = pd.DataFrame({
    'Modèle': list(results.keys()),
    'MAE Test ($)': [results[name]['MAE_test'] for name in results.keys()],
    'RMSE Test ($)': [results[name]['RMSE_test'] for name in results.keys()],
    'R² Test': [results[name]['R2_test'] for name in results.keys()],
    'MAE Train ($)': [results[name]['MAE_train'] for name in results.keys()],
    'R² Train': [results[name]['R2_train'] for name in results.keys()]
})

results_df = results_df.sort_values('R² Test', ascending=False)

print(f"\n📊 Tableau comparatif (trié par R² Test):")
print(results_df.to_string(index=False))

# Identification du meilleur modèle
best_model_name = results_df.iloc[0]['Modèle']
best_model = results[best_model_name]['model']
best_r2 = results_df.iloc[0]['R² Test']
best_mae = results_df.iloc[0]['MAE Test ($)']
best_rmse = results_df.iloc[0]['RMSE Test ($)']

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"   R² Test: {best_r2:.4f}")
print(f"   MAE Test: ${best_mae:,.2f}")
print(f"   RMSE Test: ${best_rmse:,.2f}")


# ============================================================================
# VISUALISATIONS COMPARATIVES
# ============================================================================
print("\n" + "=" * 80)
print("VISUALISATIONS DES RÉSULTATS")
print("=" * 80)

print("\n📊 Création des graphiques comparatifs...")

# Figure 2: Comparaison des modèles
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. MAE
ax1 = axes[0, 0]
mae_values = [results[name]['MAE_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#4ECDC4' for name in results.keys()]
bars1 = ax1.barh(list(results.keys()), mae_values, color=colors, alpha=0.8, 
                 edgecolor='black', linewidth=1)
ax1.set_xlabel('MAE ($)', fontsize=12)
ax1.set_title('Mean Absolute Error (MAE)', fontsize=12, fontweight='bold')
ax1.grid(alpha=0.3, axis='x')
ax1.invert_yaxis()

# 2. RMSE
ax2 = axes[0, 1]
rmse_values = [results[name]['RMSE_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#FF6B6B' for name in results.keys()]
bars2 = ax2.barh(list(results.keys()), rmse_values, color=colors, alpha=0.8,
                 edgecolor='black', linewidth=1)
ax2.set_xlabel('RMSE ($)', fontsize=12)
ax2.set_title('Root Mean Squared Error (RMSE)', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3, axis='x')
ax2.invert_yaxis()

# 3. R² Score
ax3 = axes[1, 0]
r2_values = [results[name]['R2_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#95E1D3' for name in results.keys()]
bars3 = ax3.barh(list(results.keys()), r2_values, color=colors, alpha=0.8,
                 edgecolor='black', linewidth=1)
ax3.set_xlabel('R² Score', fontsize=12)
ax3.set_title('R² Score (Coefficient de Détermination)', fontsize=12, fontweight='bold')
ax3.grid(alpha=0.3, axis='x')
ax3.invert_yaxis()
ax3.axvline(0, color='black', linewidth=1)

# 4. Train vs Test R²
ax4 = axes[1, 1]
train_r2 = [results[name]['R2_train'] for name in results.keys()]
test_r2 = [results[name]['R2_test'] for name in results.keys()]
x = np.arange(len(results))
width = 0.35
bars4a = ax4.bar(x - width/2, train_r2, width, label='Train R²', 
                 color='#4ECDC4', alpha=0.8)
bars4b = ax4.bar(x + width/2, test_r2, width, label='Test R²', 
                 color='#FF6B6B', alpha=0.8)
ax4.set_xlabel('Modèles', fontsize=12)
ax4.set_ylabel('R² Score', fontsize=12)
ax4.set_title('Comparaison Train vs Test', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(list(results.keys()), rotation=45, ha='right')
ax4.legend()
ax4.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('partie3_03_models_comparison.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: partie3_03_models_comparison.png")
plt.close()


# ============================================================================
# ANALYSE DU MEILLEUR MODÈLE
# ============================================================================
print("\n" + "=" * 80)
print(f"ANALYSE DÉTAILLÉE - {best_model_name}")
print("=" * 80)

# Prédictions du meilleur modèle
y_pred_best = best_model.predict(X_test_scaled)

# Figure 3: Analyse du meilleur modèle
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Prédictions vs Réalité
ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred_best, alpha=0.5, s=20, c='#4ECDC4', edgecolors='black', linewidth=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', linewidth=2, label='Prédiction parfaite')
ax1.set_xlabel('Prix Réels ($)', fontsize=12)
ax1.set_ylabel('Prix Prédits ($)', fontsize=12)
ax1.set_title(f'Prédictions vs Réalité - {best_model_name}', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)

# 2. Résidus
ax2 = axes[0, 1]
residuals = y_test - y_pred_best
ax2.scatter(y_pred_best, residuals, alpha=0.5, s=20, c='#FF6B6B', edgecolors='black', linewidth=0.5)
ax2.axhline(0, color='black', linestyle='--', linewidth=2)
ax2.set_xlabel('Prix Prédits ($)', fontsize=12)
ax2.set_ylabel('Résidus ($)', fontsize=12)
ax2.set_title('Analyse des Résidus', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3)

# 3. Distribution des résidus
ax3 = axes[1, 0]
ax3.hist(residuals, bins=50, color='#95E1D3', edgecolor='black', alpha=0.7)
ax3.axvline(0, color='red', linestyle='--', linewidth=2)
ax3.set_xlabel('Résidus ($)', fontsize=12)
ax3.set_ylabel('Fréquence', fontsize=12)
ax3.set_title('Distribution des Résidus', fontsize=12, fontweight='bold')
ax3.grid(alpha=0.3)

# 4. Erreurs absolues
ax4 = axes[1, 1]
abs_errors = np.abs(residuals)
ax4.hist(abs_errors, bins=50, color='#F38181', edgecolor='black', alpha=0.7)
ax4.axvline(abs_errors.mean(), color='red', linestyle='--', linewidth=2,
            label=f'Moyenne: ${abs_errors.mean():,.0f}')
ax4.set_xlabel('Erreur Absolue ($)', fontsize=12)
ax4.set_ylabel('Fréquence', fontsize=12)
ax4.set_title('Distribution des Erreurs Absolues', fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('partie3_04_best_model_analysis.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: partie3_04_best_model_analysis.png")
plt.close()


# ============================================================================
# FEATURE IMPORTANCE (si applicable)
# ============================================================================
if hasattr(best_model, 'feature_importances_'):
    print("\n" + "=" * 80)
    print("IMPORTANCE DES VARIABLES")
    print("=" * 80)
    
    print(f"\n📊 Calcul de l'importance des variables pour {best_model_name}...")
    
    importances = pd.DataFrame({
        'Feature': feature_columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\n✅ Classement des variables par importance:")
    print(importances.to_string(index=False))
    
    # Visualisation
    fig, ax = plt.subplots(figsize=(10, 6))
    importances.plot(x='Feature', y='Importance', kind='barh', ax=ax, 
                     color='#4ECDC4', legend=False)
    ax.set_title(f'Importance des Variables - {best_model_name}', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_ylabel('')
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('partie3_05_feature_importance.png', dpi=300, bbox_inches='tight')
    print("\n   ✓ Graphique sauvegardé: partie3_05_feature_importance.png")
    plt.close()


# ============================================================================
# OPTIMISATION DU MEILLEUR MODÈLE (OPTIONNEL)
# ============================================================================
print("\n" + "=" * 80)
print("OPTIMISATION PAR GRID SEARCH (OPTIONNEL)")
print("=" * 80)

# Optimisation uniquement pour Random Forest et Gradient Boosting
if best_model_name in ['Random Forest', 'Gradient Boosting']:
    print(f"\n🔍 Optimisation de {best_model_name} avec GridSearchCV...")
    
    if best_model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
    else:  # Gradient Boosting
        param_grid = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'subsample': [0.8, 1.0]
        }
    
    grid_search = GridSearchCV(
        best_model.__class__(random_state=42),
        param_grid,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=1
    )
    
    print("   (Cela peut prendre quelques minutes...)")
    grid_search.fit(X_train_scaled, y_train)
    
    optimized_model = grid_search.best_estimator_
    optimized_score = grid_search.best_score_
    optimized_test_score = optimized_model.score(X_test_scaled, y_test)
    
    print(f"\n✅ Optimisation terminée!")
    print(f"\n🏆 Meilleurs paramètres:")
    for param, value in grid_search.best_params_.items():
        print(f"   {param}: {value}")
    
    print(f"\n📊 Performances:")
    print(f"   R² CV (moyenne): {optimized_score:.4f}")
    print(f"   R² Test: {optimized_test_score:.4f}")
    print(f"   Amélioration: {(optimized_test_score - best_r2):.4f}")
    
    # Utiliser le modèle optimisé si meilleur
    if optimized_test_score > best_r2:
        best_model = optimized_model
        best_r2 = optimized_test_score
        print(f"\n✅ Modèle optimisé adopté!")
else:
    print(f"\n⚠️  Optimisation non applicable pour {best_model_name}")
    print(f"   (GridSearch typiquement utilisé pour Random Forest et Gradient Boosting)")


# ============================================================================
# SAUVEGARDE DU MODÈLE
# ============================================================================
print("\n" + "=" * 80)
print("SAUVEGARDE DU MEILLEUR MODÈLE")
print("=" * 80)

model_filename = 'partie3_house_prices.pkl'
scaler_filename = 'partie3_scaler.pkl'

print(f"\n💾 Sauvegarde du modèle '{best_model_name}'...")

with open(model_filename, 'wb') as f:
    pickle.dump(best_model, f)

with open(scaler_filename, 'wb') as f:
    pickle.dump(scaler, f)

print(f"   ✓ Modèle sauvegardé: {model_filename}")
print(f"   ✓ Scaler sauvegardé: {scaler_filename}")


# ============================================================================
# RAPPORT FINAL
# ============================================================================
print("\n" + "=" * 80)
print("RAPPORT FINAL - PARTIE 3")
print("=" * 80)

print(f"\n📊 DATASET:")
print(f"   Nom: California Housing")
print(f"   Source: scikit-learn")
print(f"   Taille: {df.shape[0]:,} maisons × {df.shape[1]} variables")
print(f"   Période: Années 1990")
print(f"   Région: Californie, USA")

print(f"\n🎯 PROBLÈME:")
print(f"   Type: Régression")
print(f"   Cible: Prix médian des maisons (en $)")
print(f"   Objectif: Prédire le prix en fonction des caractéristiques du quartier")

print(f"\n🤖 MODÈLES TESTÉS: {len(models)}")
for i, name in enumerate(results.keys(), 1):
    print(f"   {i}. {name}")

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"\n📈 PERFORMANCES SUR L'ENSEMBLE DE TEST:")
print(f"   • R² Score: {best_r2:.4f} ({best_r2*100:.2f}%)")
print(f"   • MAE: ${best_mae:,.2f}")
print(f"   • RMSE: ${best_rmse:,.2f}")

print(f"\n💬 INTERPRÉTATION:")
print(f"   • Le modèle explique {best_r2*100:.2f}% de la variance des prix")
print(f"   • Erreur moyenne absolue: ${best_mae:,.0f}")
print(f"   • L'erreur typique est de ±${best_rmse:,.0f}")

# Calcul du pourcentage d'erreur
mean_price = y_test.mean()
error_percentage = (best_mae / mean_price) * 100
print(f"   • Erreur relative: {error_percentage:.2f}% du prix moyen")

# Variables importantes
if hasattr(best_model, 'feature_importances_'):
    print(f"\n📊 TOP 3 VARIABLES LES PLUS IMPORTANTES:")
    top_features = importances.head(3)
    for i, row in enumerate(top_features.itertuples(), 1):
        print(f"   {i}. {row.Feature} ({row.Importance:.4f})")

# Statistiques sur les erreurs
print(f"\n📉 STATISTIQUES DES ERREURS:")
residuals_final = y_test - best_model.predict(X_test_scaled)
print(f"   • Erreur min: ${residuals_final.min():,.2f}")
print(f"   • Erreur max: ${residuals_final.max():,.2f}")
print(f"   • Erreur moyenne: ${residuals_final.mean():,.2f}")
print(f"   • Écart-type erreurs: ${residuals_final.std():,.2f}")

# Résumé des fichiers générés
print("\n" + "=" * 80)
print("FICHIERS GÉNÉRÉS")
print("=" * 80)

print("\n📁 Graphiques créés:")
graphiques = [
    'partie3_01_exploration.png',
    'partie3_02_correlation_matrix.png',
    'partie3_03_models_comparison.png',
    'partie3_04_best_model_analysis.png'
]

if hasattr(best_model, 'feature_importances_'):
    graphiques.append('partie3_05_feature_importance.png')

for i, filename in enumerate(graphiques, 1):
    print(f"   {i}. {filename}")

print("\n📁 Modèles sauvegardés:")
print(f"   1. {model_filename}")
print(f"   2. {scaler_filename}")

print("\n" + "=" * 80)
print("✅ PARTIE 3 TERMINÉE AVEC SUCCÈS!")
print("=" * 80)
print(f"\nTemps d'exécution: {datetime.now()}")
print("\n🎉 Félicitations! Votre Partie 3 est maintenant complète!")
print("\n📋 Prochaines étapes:")
print("   1. Consultez tous les graphiques générés")
print("   2. Intégrez les résultats dans votre rapport PDF")
print("   3. Expliquez votre méthodologie et vos choix")
print("   4. Comparez avec les Parties 1 et 2")
print("   5. Rédigez une conclusion générale du TP")
print("\n" + "=" * 80)
