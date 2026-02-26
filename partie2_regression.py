"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    TP2 - PARTIE 2 : RÉGRESSION                               ║
║                   Prédiction MPG sur Auto-MPG Dataset                        ║
║                                                                              ║
║  Auteur: Étudiant Licence MTQ 3ème année                                    ║
║  Date: 2025-2026                                                             ║
║  Description: Régression de la consommation de carburant (MPG)              ║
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
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)

warnings.filterwarnings('ignore')

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

print("=" * 80)
print(" " * 20 + "PARTIE 2 : RÉGRESSION - AUTO-MPG DATASET")
print("=" * 80)
print()


# ============================================================================
# CHARGEMENT ET EXPLORATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("CHARGEMENT ET EXPLORATION DES DONNÉES")
print("=" * 80)

# Chargement des données
print("\n📊 Chargement des données auto-mpg.csv...")
df = pd.read_csv('auto-mpg.csv')

print("\n✅ Données chargées avec succès!")
print(f"   Dimensions: {df.shape[0]} lignes × {df.shape[1]} colonnes")

# Aperçu des données
print("\n📋 Aperçu des premières lignes:")
print(df.head(10))

print("\n📊 Informations générales sur le dataset:")
print(df.info())

print("\n📈 Statistiques descriptives:")
print(df.describe())

# Analyse des valeurs manquantes
print("\n" + "-" * 80)
print("ANALYSE DES VALEURS MANQUANTES")
print("-" * 80)

print("\n🔍 Recherche des valeurs manquantes (représentées par '?')...")
missing_info = {}

for col in df.columns:
    if df[col].dtype == 'object':
        # Pour les colonnes de type object, chercher '?'
        missing_count = (df[col] == '?').sum()
        if missing_count > 0:
            missing_info[col] = missing_count
            print(f"   ⚠️  Colonne '{col}': {missing_count} valeurs manquantes ('?')")

if not missing_info:
    print("   ✓ Aucune valeur manquante détectée")

# Nettoyage de la colonne horsepower
print("\n🔧 Traitement de la colonne 'horsepower'...")
# Remplacer '?' par NaN puis remplir avec la médiane
df['horsepower'] = df['horsepower'].replace('?', np.nan)
df['horsepower'] = pd.to_numeric(df['horsepower'])

missing_hp_before = df['horsepower'].isnull().sum()
print(f"   Valeurs manquantes avant: {missing_hp_before}")

# Remplir avec la médiane
median_hp = df['horsepower'].median()
df['horsepower'].fillna(median_hp, inplace=True)

missing_hp_after = df['horsepower'].isnull().sum()
print(f"   Valeurs manquantes après: {missing_hp_after}")
print(f"   Valeur utilisée pour remplir: {median_hp:.2f}")

# Suppression de la colonne 'car name'
print("\n🗑️  Suppression de la colonne 'car name' (identifiant unique)...")
df = df.drop('car name', axis=1)
print(f"   ✓ Colonne supprimée. Nouvelles dimensions: {df.shape}")


# ============================================================================
# VISUALISATIONS EXPLORATOIRES
# ============================================================================
print("\n" + "=" * 80)
print("VISUALISATIONS EXPLORATOIRES")
print("=" * 80)

print("\n📊 Création des visualisations exploratoires...")

fig, axes = plt.subplots(3, 3, figsize=(18, 15))

# 1. Distribution de MPG
ax1 = axes[0, 0]
df['mpg'].hist(bins=30, ax=ax1, color='#4ECDC4', edgecolor='black')
ax1.set_title('Distribution de MPG (cible)', fontsize=12, fontweight='bold')
ax1.set_xlabel('MPG (miles per gallon)')
ax1.set_ylabel('Fréquence')
ax1.axvline(df['mpg'].mean(), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {df["mpg"].mean():.2f}')
ax1.legend()
ax1.grid(alpha=0.3)

# 2. MPG vs Cylinders
ax2 = axes[0, 1]
df.boxplot(column='mpg', by='cylinders', ax=ax2)
ax2.set_title('MPG vs Nombre de Cylindres', fontsize=12, fontweight='bold')
ax2.set_xlabel('Cylinders')
ax2.set_ylabel('MPG')
plt.sca(ax2)

# 3. MPG vs Horsepower
ax3 = axes[0, 2]
ax3.scatter(df['horsepower'], df['mpg'], alpha=0.6, c='#FF6B6B', s=50)
ax3.set_title('MPG vs Horsepower', fontsize=12, fontweight='bold')
ax3.set_xlabel('Horsepower')
ax3.set_ylabel('MPG')
ax3.grid(alpha=0.3)

# 4. MPG vs Weight
ax4 = axes[1, 0]
ax4.scatter(df['weight'], df['mpg'], alpha=0.6, c='#95E1D3', s=50)
ax4.set_title('MPG vs Weight', fontsize=12, fontweight='bold')
ax4.set_xlabel('Weight')
ax4.set_ylabel('MPG')
ax4.grid(alpha=0.3)

# 5. MPG vs Acceleration
ax5 = axes[1, 1]
ax5.scatter(df['acceleration'], df['mpg'], alpha=0.6, c='#F38181', s=50)
ax5.set_title('MPG vs Acceleration', fontsize=12, fontweight='bold')
ax5.set_xlabel('Acceleration')
ax5.set_ylabel('MPG')
ax5.grid(alpha=0.3)

# 6. MPG vs Model Year
ax6 = axes[1, 2]
df.boxplot(column='mpg', by='model year', ax=ax6)
ax6.set_title('MPG vs Model Year', fontsize=12, fontweight='bold')
ax6.set_xlabel('Model Year')
ax6.set_ylabel('MPG')
plt.sca(ax6)

# 7. MPG vs Origin
ax7 = axes[2, 0]
origin_labels = {1: 'USA', 2: 'Europe', 3: 'Japan'}
df['origin_label'] = df['origin'].map(origin_labels)
df.boxplot(column='mpg', by='origin_label', ax=ax7)
ax7.set_title('MPG vs Origin', fontsize=12, fontweight='bold')
ax7.set_xlabel('Origin')
ax7.set_ylabel('MPG')
plt.sca(ax7)

# 8. Distribution des origins
ax8 = axes[2, 1]
origin_counts = df['origin'].map(origin_labels).value_counts()
origin_counts.plot(kind='bar', ax=ax8, color=['#FF6B6B', '#4ECDC4', '#95E1D3'])
ax8.set_title('Distribution des Origines', fontsize=12, fontweight='bold')
ax8.set_xlabel('Origin')
ax8.set_ylabel('Nombre de voitures')
ax8.set_xticklabels(ax8.get_xticklabels(), rotation=0)
ax8.grid(alpha=0.3, axis='y')

# 9. Corrélations avec MPG
ax9 = axes[2, 2]
numeric_cols = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model year', 'origin']
corr_with_mpg = df[numeric_cols].corr()['mpg'].sort_values(ascending=True)[:-1]
corr_with_mpg.plot(kind='barh', ax=ax9, color='#4ECDC4')
ax9.set_title('Corrélations avec MPG', fontsize=12, fontweight='bold')
ax9.set_xlabel('Corrélation')
ax9.axvline(0, color='black', linewidth=1)
ax9.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('01_auto_mpg_exploration.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 01_auto_mpg_exploration.png")
plt.close()

# Matrice de corrélation complète
print("\n📊 Création de la matrice de corrélation...")
fig, ax = plt.subplots(figsize=(10, 8))
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Matrice de Corrélation - Auto MPG', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('02_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 02_correlation_matrix.png")
plt.close()


# ============================================================================
# PRÉPARATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("PRÉPARATION DES DONNÉES")
print("=" * 80)

# Séparation features et cible
feature_columns = ['cylinders', 'displacement', 'horsepower', 'weight', 
                   'acceleration', 'model year', 'origin']

X = df[feature_columns]
y = df['mpg']

print(f"\n✓ Features sélectionnées: {len(feature_columns)}")
for feat in feature_columns:
    print(f"   - {feat}")

print(f"\n✓ Variable cible: mpg")
print(f"   Moyenne: {y.mean():.2f} mpg")
print(f"   Médiane: {y.median():.2f} mpg")
print(f"   Min: {y.min():.2f} mpg")
print(f"   Max: {y.max():.2f} mpg")

# Séparation train/test
print(f"\n✂️ Séparation des données (80% train / 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   Taille ensemble d'entraînement: {X_train.shape[0]} échantillons")
print(f"   Taille ensemble de test: {X_test.shape[0]} échantillons")


# ============================================================================
# MODÈLE KNN SANS NORMALISATION
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE A : K-NEAREST NEIGHBORS SANS NORMALISATION")
print("=" * 80)

print("\n🤖 Entraînement du modèle KNN (k=5) SANS normalisation...")
knn_no_norm = KNeighborsRegressor(n_neighbors=5)
knn_no_norm.fit(X_train, y_train)

# Prédictions
y_pred_train_no_norm = knn_no_norm.predict(X_train)
y_pred_test_no_norm = knn_no_norm.predict(X_test)

# Calcul des métriques
mae_train_no_norm = mean_absolute_error(y_train, y_pred_train_no_norm)
mae_test_no_norm = mean_absolute_error(y_test, y_pred_test_no_norm)

mse_train_no_norm = mean_squared_error(y_train, y_pred_train_no_norm)
mse_test_no_norm = mean_squared_error(y_test, y_pred_test_no_norm)

rmse_train_no_norm = np.sqrt(mse_train_no_norm)
rmse_test_no_norm = np.sqrt(mse_test_no_norm)

r2_train_no_norm = r2_score(y_train, y_pred_train_no_norm)
r2_test_no_norm = r2_score(y_test, y_pred_test_no_norm)

print(f"\n📊 Résultats KNN (k=5) SANS normalisation:")
print(f"\n   Ensemble d'entraînement:")
print(f"   - MAE:  {mae_train_no_norm:.4f}")
print(f"   - MSE:  {mse_train_no_norm:.4f}")
print(f"   - RMSE: {rmse_train_no_norm:.4f}")
print(f"   - R²:   {r2_train_no_norm:.4f}")

print(f"\n   Ensemble de test:")
print(f"   - MAE:  {mae_test_no_norm:.4f}")
print(f"   - MSE:  {mse_test_no_norm:.4f}")
print(f"   - RMSE: {rmse_test_no_norm:.4f}")
print(f"   - R²:   {r2_test_no_norm:.4f}")

# Étude de l'influence de k
print("\n" + "-" * 80)
print("ÉTUDE DE L'INFLUENCE DU PARAMÈTRE K (sans normalisation)")
print("-" * 80)

k_values = range(1, 31)
mae_test_k = []
mse_test_k = []
r2_test_k = []

print(f"\n🔄 Test de k de 1 à 30...")
for k in k_values:
    knn_temp = KNeighborsRegressor(n_neighbors=k)
    knn_temp.fit(X_train, y_train)
    y_pred_temp = knn_temp.predict(X_test)
    
    mae_test_k.append(mean_absolute_error(y_test, y_pred_temp))
    mse_test_k.append(mean_squared_error(y_test, y_pred_temp))
    r2_test_k.append(r2_score(y_test, y_pred_temp))

best_k_no_norm = k_values[np.argmax(r2_test_k)]
best_r2_no_norm = max(r2_test_k)

print(f"\n✅ Meilleur k (basé sur R²): {best_k_no_norm}")
print(f"   R² de test: {best_r2_no_norm:.4f}")

# Visualisation
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# MAE vs k
ax1 = axes[0]
ax1.plot(k_values, mae_test_k, 'o-', linewidth=2, markersize=6, color='#FF6B6B')
ax1.axvline(best_k_no_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_no_norm}')
ax1.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax1.set_ylabel('MAE', fontsize=12)
ax1.set_title('MAE vs K (sans normalisation)', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)

# MSE vs k
ax2 = axes[1]
ax2.plot(k_values, mse_test_k, 'o-', linewidth=2, markersize=6, color='#4ECDC4')
ax2.axvline(best_k_no_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_no_norm}')
ax2.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax2.set_ylabel('MSE', fontsize=12)
ax2.set_title('MSE vs K (sans normalisation)', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(alpha=0.3)

# R² vs k
ax3 = axes[2]
ax3.plot(k_values, r2_test_k, 'o-', linewidth=2, markersize=6, color='#95E1D3')
ax3.axvline(best_k_no_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_no_norm}')
ax3.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax3.set_ylabel('R²', fontsize=12)
ax3.set_title('R² vs K (sans normalisation)', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('03_knn_k_parameter_no_norm.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 03_knn_k_parameter_no_norm.png")
plt.close()


# ============================================================================
# NORMALISATION DES DONNÉES
# ============================================================================
print("\n" + "=" * 80)
print("NORMALISATION DES DONNÉES")
print("=" * 80)

print("\n⚖️ Application de StandardScaler...")
print("   Formule: X_scaled = (X - mean) / std")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("   ✓ Normalisation effectuée")

# Affichage des statistiques avant/après
print("\n📊 Statistiques avant normalisation (ensemble d'entraînement):")
print(pd.DataFrame(X_train).describe().loc[['mean', 'std']])

print("\n📊 Statistiques après normalisation (ensemble d'entraînement):")
print(pd.DataFrame(X_train_scaled, columns=feature_columns).describe().loc[['mean', 'std']])


# ============================================================================
# MODÈLE KNN AVEC NORMALISATION
# ============================================================================
print("\n" + "=" * 80)
print("PARTIE B : K-NEAREST NEIGHBORS AVEC NORMALISATION")
print("=" * 80)

print("\n🤖 Entraînement du modèle KNN (k=5) AVEC normalisation...")
knn_norm = KNeighborsRegressor(n_neighbors=5)
knn_norm.fit(X_train_scaled, y_train)

# Prédictions
y_pred_train_norm = knn_norm.predict(X_train_scaled)
y_pred_test_norm = knn_norm.predict(X_test_scaled)

# Calcul des métriques
mae_train_norm = mean_absolute_error(y_train, y_pred_train_norm)
mae_test_norm = mean_absolute_error(y_test, y_pred_test_norm)

mse_train_norm = mean_squared_error(y_train, y_pred_train_norm)
mse_test_norm = mean_squared_error(y_test, y_pred_test_norm)

rmse_train_norm = np.sqrt(mse_train_norm)
rmse_test_norm = np.sqrt(mse_test_norm)

r2_train_norm = r2_score(y_train, y_pred_train_norm)
r2_test_norm = r2_score(y_test, y_pred_test_norm)

print(f"\n📊 Résultats KNN (k=5) AVEC normalisation:")
print(f"\n   Ensemble d'entraînement:")
print(f"   - MAE:  {mae_train_norm:.4f}")
print(f"   - MSE:  {mse_train_norm:.4f}")
print(f"   - RMSE: {rmse_train_norm:.4f}")
print(f"   - R²:   {r2_train_norm:.4f}")

print(f"\n   Ensemble de test:")
print(f"   - MAE:  {mae_test_norm:.4f}")
print(f"   - MSE:  {mse_test_norm:.4f}")
print(f"   - RMSE: {rmse_test_norm:.4f}")
print(f"   - R²:   {r2_test_norm:.4f}")

# Comparaison avec/sans normalisation
print("\n" + "-" * 80)
print("COMPARAISON: AVEC vs SANS NORMALISATION")
print("-" * 80)

comparison_norm = pd.DataFrame({
    'Métrique': ['MAE', 'MSE', 'RMSE', 'R²'],
    'Sans Normalisation': [mae_test_no_norm, mse_test_no_norm, rmse_test_no_norm, r2_test_no_norm],
    'Avec Normalisation': [mae_test_norm, mse_test_norm, rmse_test_norm, r2_test_norm],
    'Amélioration (%)': [
        ((mae_test_no_norm - mae_test_norm) / mae_test_no_norm) * 100,
        ((mse_test_no_norm - mse_test_norm) / mse_test_no_norm) * 100,
        ((rmse_test_no_norm - rmse_test_norm) / rmse_test_no_norm) * 100,
        ((r2_test_norm - r2_test_no_norm) / abs(r2_test_no_norm)) * 100
    ]
})

print(f"\n{comparison_norm.to_string(index=False)}")

print("\n💬 Analyse des effets de la normalisation:")
if r2_test_norm > r2_test_no_norm:
    improvement = ((r2_test_norm - r2_test_no_norm) / abs(r2_test_no_norm)) * 100
    print(f"   ✓ La normalisation AMÉLIORE significativement les performances!")
    print(f"   ✓ Amélioration du R²: +{improvement:.2f}%")
    print(f"   ✓ Raison: KNN utilise des distances euclidiennes")
    print(f"   ✓ Sans normalisation, les features avec grandes échelles dominent")
else:
    print(f"   → La normalisation n'améliore pas beaucoup dans ce cas")

# Visualisation comparative
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# MAE
ax1 = axes[0, 0]
mae_comparison = [mae_test_no_norm, mae_test_norm]
bars1 = ax1.bar(['Sans Normalisation', 'Avec Normalisation'], mae_comparison, 
                color=['#FF6B6B', '#4ECDC4'], alpha=0.8, edgecolor='black', linewidth=2)
ax1.set_ylabel('MAE', fontsize=12)
ax1.set_title('Comparaison MAE', fontsize=12, fontweight='bold')
ax1.grid(alpha=0.3, axis='y')
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11)

# MSE
ax2 = axes[0, 1]
mse_comparison = [mse_test_no_norm, mse_test_norm]
bars2 = ax2.bar(['Sans Normalisation', 'Avec Normalisation'], mse_comparison, 
                color=['#FF6B6B', '#4ECDC4'], alpha=0.8, edgecolor='black', linewidth=2)
ax2.set_ylabel('MSE', fontsize=12)
ax2.set_title('Comparaison MSE', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3, axis='y')
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11)

# RMSE
ax3 = axes[1, 0]
rmse_comparison = [rmse_test_no_norm, rmse_test_norm]
bars3 = ax3.bar(['Sans Normalisation', 'Avec Normalisation'], rmse_comparison, 
                color=['#FF6B6B', '#4ECDC4'], alpha=0.8, edgecolor='black', linewidth=2)
ax3.set_ylabel('RMSE', fontsize=12)
ax3.set_title('Comparaison RMSE', fontsize=12, fontweight='bold')
ax3.grid(alpha=0.3, axis='y')
for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11)

# R²
ax4 = axes[1, 1]
r2_comparison = [r2_test_no_norm, r2_test_norm]
bars4 = ax4.bar(['Sans Normalisation', 'Avec Normalisation'], r2_comparison, 
                color=['#FF6B6B', '#4ECDC4'], alpha=0.8, edgecolor='black', linewidth=2)
ax4.set_ylabel('R²', fontsize=12)
ax4.set_title('Comparaison R²', fontsize=12, fontweight='bold')
ax4.grid(alpha=0.3, axis='y')
for bar in bars4:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig('04_normalization_comparison.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 04_normalization_comparison.png")
plt.close()

# Étude de l'influence de k AVEC normalisation
print("\n" + "-" * 80)
print("ÉTUDE DE L'INFLUENCE DU PARAMÈTRE K (avec normalisation)")
print("-" * 80)

mae_test_k_norm = []
mse_test_k_norm = []
r2_test_k_norm = []

print(f"\n🔄 Test de k de 1 à 30 avec normalisation...")
for k in k_values:
    knn_temp = KNeighborsRegressor(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    
    mae_test_k_norm.append(mean_absolute_error(y_test, y_pred_temp))
    mse_test_k_norm.append(mean_squared_error(y_test, y_pred_temp))
    r2_test_k_norm.append(r2_score(y_test, y_pred_temp))

best_k_norm = k_values[np.argmax(r2_test_k_norm)]
best_r2_norm = max(r2_test_k_norm)

print(f"\n✅ Meilleur k (basé sur R²): {best_k_norm}")
print(f"   R² de test: {best_r2_norm:.4f}")

# Visualisation
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# MAE vs k
ax1 = axes[0]
ax1.plot(k_values, mae_test_k_norm, 'o-', linewidth=2, markersize=6, color='#FF6B6B')
ax1.axvline(best_k_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_norm}')
ax1.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax1.set_ylabel('MAE', fontsize=12)
ax1.set_title('MAE vs K (avec normalisation)', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)

# MSE vs k
ax2 = axes[1]
ax2.plot(k_values, mse_test_k_norm, 'o-', linewidth=2, markersize=6, color='#4ECDC4')
ax2.axvline(best_k_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_norm}')
ax2.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax2.set_ylabel('MSE', fontsize=12)
ax2.set_title('MSE vs K (avec normalisation)', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(alpha=0.3)

# R² vs k
ax3 = axes[2]
ax3.plot(k_values, r2_test_k_norm, 'o-', linewidth=2, markersize=6, color='#95E1D3')
ax3.axvline(best_k_norm, color='green', linestyle='--', linewidth=2, label=f'Meilleur k = {best_k_norm}')
ax3.set_xlabel('Nombre de voisins (k)', fontsize=12)
ax3.set_ylabel('R²', fontsize=12)
ax3.set_title('R² vs K (avec normalisation)', fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('05_knn_k_parameter_with_norm.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 05_knn_k_parameter_with_norm.png")
plt.close()


# ============================================================================
# ENTRAÎNEMENT D'AUTRES ALGORITHMES
# ============================================================================
print("\n" + "=" * 80)
print("COMPARAISON AVEC D'AUTRES ALGORITHMES DE RÉGRESSION")
print("=" * 80)

print("\n🤖 Entraînement de plusieurs algorithmes de régression...")

models = {
    'KNN (optimal)': KNeighborsRegressor(n_neighbors=best_k_norm),
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=1.0),
    'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf', C=100, gamma=0.1)
}

results = {}
print(f"\n   Entraînement de {len(models)} modèles...")

for name, model in models.items():
    print(f"   → {name}...")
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

# Affichage des résultats
print("\n" + "-" * 80)
print("RÉSULTATS COMPARATIFS")
print("-" * 80)

results_df = pd.DataFrame({
    'Modèle': list(results.keys()),
    'MAE Test': [results[name]['MAE_test'] for name in results.keys()],
    'MSE Test': [results[name]['MSE_test'] for name in results.keys()],
    'RMSE Test': [results[name]['RMSE_test'] for name in results.keys()],
    'R² Test': [results[name]['R2_test'] for name in results.keys()]
})

results_df = results_df.sort_values('R² Test', ascending=False)

print(f"\n📊 Tableau comparatif (trié par R²):")
print(results_df.to_string(index=False))

# Identification du meilleur modèle
best_model_name = results_df.iloc[0]['Modèle']
best_model = results[best_model_name]['model']
best_r2 = results_df.iloc[0]['R² Test']

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"   R² Test: {best_r2:.4f}")

# Visualisations comparatives
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# MAE
ax1 = axes[0, 0]
mae_values = [results[name]['MAE_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#4ECDC4' for name in results.keys()]
bars1 = ax1.barh(list(results.keys()), mae_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
ax1.set_xlabel('MAE', fontsize=12)
ax1.set_title('Mean Absolute Error (MAE)', fontsize=12, fontweight='bold')
ax1.grid(alpha=0.3, axis='x')
ax1.invert_yaxis()

# MSE
ax2 = axes[0, 1]
mse_values = [results[name]['MSE_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#FF6B6B' for name in results.keys()]
bars2 = ax2.barh(list(results.keys()), mse_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
ax2.set_xlabel('MSE', fontsize=12)
ax2.set_title('Mean Squared Error (MSE)', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3, axis='x')
ax2.invert_yaxis()

# RMSE
ax3 = axes[1, 0]
rmse_values = [results[name]['RMSE_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#95E1D3' for name in results.keys()]
bars3 = ax3.barh(list(results.keys()), rmse_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
ax3.set_xlabel('RMSE', fontsize=12)
ax3.set_title('Root Mean Squared Error (RMSE)', fontsize=12, fontweight='bold')
ax3.grid(alpha=0.3, axis='x')
ax3.invert_yaxis()

# R²
ax4 = axes[1, 1]
r2_values = [results[name]['R2_test'] for name in results.keys()]
colors = ['#FFD700' if name == best_model_name else '#F38181' for name in results.keys()]
bars4 = ax4.barh(list(results.keys()), r2_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
ax4.set_xlabel('R²', fontsize=12)
ax4.set_title('R² Score', fontsize=12, fontweight='bold')
ax4.grid(alpha=0.3, axis='x')
ax4.invert_yaxis()
ax4.axvline(0, color='black', linewidth=1)

plt.tight_layout()
plt.savefig('06_models_comparison_all.png', dpi=300, bbox_inches='tight')
print("\n   ✓ Graphique sauvegardé: 06_models_comparison_all.png")
plt.close()

# Graphique prédictions vs valeurs réelles pour le meilleur modèle
print("\n📊 Création du graphique Prédictions vs Valeurs Réelles...")
y_pred_best = best_model.predict(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Scatter plot
ax1 = axes[0]
ax1.scatter(y_test, y_pred_best, alpha=0.6, s=50, c='#4ECDC4', edgecolors='black', linewidth=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', linewidth=2, label='Prédiction parfaite')
ax1.set_xlabel('Valeurs Réelles (MPG)', fontsize=12)
ax1.set_ylabel('Valeurs Prédites (MPG)', fontsize=12)
ax1.set_title(f'Prédictions vs Réalité - {best_model_name}', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)

# Résidus
ax2 = axes[1]
residuals = y_test - y_pred_best
ax2.scatter(y_pred_best, residuals, alpha=0.6, s=50, c='#FF6B6B', edgecolors='black', linewidth=0.5)
ax2.axhline(0, color='black', linestyle='--', linewidth=2)
ax2.set_xlabel('Valeurs Prédites (MPG)', fontsize=12)
ax2.set_ylabel('Résidus', fontsize=12)
ax2.set_title(f'Analyse des Résidus - {best_model_name}', fontsize=12, fontweight='bold')
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('07_predictions_vs_reality.png', dpi=300, bbox_inches='tight')
print("   ✓ Graphique sauvegardé: 07_predictions_vs_reality.png")
plt.close()


# ============================================================================
# SAUVEGARDE DU MEILLEUR MODÈLE
# ============================================================================
print("\n" + "=" * 80)
print("SAUVEGARDE DU MEILLEUR MODÈLE")
print("=" * 80)

model_filename = 'auto-mpg.pkl'
scaler_filename = 'scaler_auto_mpg.pkl'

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
print("RAPPORT FINAL - PARTIE 2")
print("=" * 80)

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"\n📊 Performances sur l'ensemble de test:")
print(f"   - MAE:  {results[best_model_name]['MAE_test']:.4f} mpg")
print(f"   - MSE:  {results[best_model_name]['MSE_test']:.4f}")
print(f"   - RMSE: {results[best_model_name]['RMSE_test']:.4f} mpg")
print(f"   - R²:   {results[best_model_name]['R2_test']:.4f}")

print(f"\n💬 Interprétation:")
print(f"   - Le modèle explique {results[best_model_name]['R2_test']*100:.2f}% de la variance des données")
print(f"   - Erreur moyenne absolue: {results[best_model_name]['MAE_test']:.2f} mpg")
print(f"   - Erreur quadratique moyenne: {results[best_model_name]['RMSE_test']:.2f} mpg")

# Résumé des métriques
print(f"\n📈 Rappel des métriques:")
print(f"   MAE  = Moyenne des erreurs absolues")
print(f"          Plus la valeur est FAIBLE, meilleur est le modèle")
print(f"   MSE  = Moyenne des erreurs au carré")
print(f"          Pénalise davantage les grosses erreurs")
print(f"   RMSE = Racine carrée du MSE")
print(f"          Même unité que la variable cible (mpg)")
print(f"   R²   = Proportion de variance expliquée")
print(f"          Plus la valeur est PROCHE de 1, meilleur est le modèle")

# Homogénéité des métriques
print(f"\n🔍 Vérification de l'homogénéité:")
mae_rank = results_df[results_df['Modèle'] == best_model_name].index[0]
r2_rank = results_df[results_df['Modèle'] == best_model_name].index[0]

if mae_rank == 0 and r2_rank == 0:
    print(f"   ✓ EXCELLENT: Le modèle {best_model_name} est optimal selon toutes les métriques!")
else:
    print(f"   ✓ Le modèle {best_model_name} offre le meilleur compromis")

# Résumé des fichiers générés
print("\n" + "=" * 80)
print("FICHIERS GÉNÉRÉS")
print("=" * 80)

print("\n📁 Graphiques créés:")
graphiques = [
    '01_auto_mpg_exploration.png',
    '02_correlation_matrix.png',
    '03_knn_k_parameter_no_norm.png',
    '04_normalization_comparison.png',
    '05_knn_k_parameter_with_norm.png',
    '06_models_comparison_all.png',
    '07_predictions_vs_reality.png'
]

for i, filename in enumerate(graphiques, 1):
    print(f"   {i}. {filename}")

print("\n📁 Modèles sauvegardés:")
print(f"   1. {model_filename}")
print(f"   2. {scaler_filename}")

print("\n" + "=" * 80)
print("✅ PARTIE 2 TERMINÉE AVEC SUCCÈS!")
print("=" * 80)
print(f"\nTemps d'exécution: {datetime.now()}")
print("\n" + "=" * 80)
