# 🚀 GUIDE DE DÉPLOIEMENT STREAMLIT

## Application Web Interactive pour les 3 Modèles ML

---

## 📋 APERÇU

Cette application Streamlit déploie les **3 modèles** de Machine Learning développés dans le TP2 :

1. **💰 Classification de Revenu** (Census Dataset)
2. **🚗 Consommation de Carburant** (Auto-MPG Dataset)
3. **🏡 Prix Immobilier** (California Housing Dataset)

---

## 🎯 FONCTIONNALITÉS

### ✨ Interface Utilisateur
- 🎨 Design moderne et professionnel
- 📱 Responsive (fonctionne sur mobile/tablette/desktop)
- 🌈 Palette de couleurs harmonieuse
- 📊 Graphiques interactifs (Plotly)
- 🗺️ Cartes géographiques

### 🤖 Fonctionnalités ML
- **Prédictions en temps réel** pour les 3 modèles
- **Visualisations interactives** des résultats
- **Interprétations détaillées** des prédictions
- **Comparaisons** avec moyennes et références
- **Recommandations** basées sur les résultats

### 📊 Pages Disponibles
1. **🏠 Accueil** - Présentation et statistiques
2. **💰 Partie 1** - Classification revenu avec 29 paramètres
3. **🚗 Partie 2** - Consommation voiture avec 7 paramètres
4. **🏡 Partie 3** - Prix immobilier avec 8 paramètres + carte
5. **📊 Comparaison** - Vue d'ensemble des 3 modèles
6. **ℹ️ À propos** - Documentation complète

---

## ⚙️ INSTALLATION

### Prérequis
- Python 3.8 ou supérieur
- Les 3 modèles ML déjà entraînés (fichiers .pkl)

### Étape 1 : Installer les dépendances

Les dépendances Streamlit sont déjà dans `requirements.txt`. Si vous devez les installer manuellement :

```bash
pip install streamlit plotly
```

Ou installez tout d'un coup :
```bash
pip install -r requirements.txt
```

---

## 🚀 LANCEMENT DE L'APPLICATION

### Méthode 1 : Depuis le dossier du projet

```bash
cd tp2_ml_project
streamlit run app_streamlit.py
```

### Méthode 2 : Avec chemin complet

```bash
streamlit run /chemin/vers/tp2_ml_project/app_streamlit.py
```

### Ce qui va se passer :

1. ⚡ Streamlit démarre un serveur local
2. 🌐 Ouvre automatiquement votre navigateur
3. 📍 URL par défaut : `http://localhost:8501`
4. ✅ L'application est prête à l'emploi !

---

## 📁 STRUCTURE DES FICHIERS REQUIS

Pour que l'application fonctionne, vous devez avoir dans le même dossier :

```
tp2_ml_project/
│
├── app_streamlit.py                 ← L'application Streamlit
│
├── census.pkl                       ← Modèle Partie 1 (requis)
├── scaler_census.pkl                ← Scaler Partie 1 (requis)
│
├── auto-mpg.pkl                     ← Modèle Partie 2 (requis)
├── scaler_auto_mpg.pkl              ← Scaler Partie 2 (requis)
│
├── partie3_house_prices.pkl         ← Modèle Partie 3 (optionnel)
└── partie3_scaler.pkl               ← Scaler Partie 3 (optionnel)
```

**Important :**
- Si les modèles Partie 1 et 2 ne sont pas trouvés, l'app affichera un message d'erreur
- Si le modèle Partie 3 n'est pas trouvé, l'app utilisera un modèle de démonstration

---

## 🎮 UTILISATION DE L'APPLICATION

### Page 1 : Accueil
- Vue d'ensemble du projet
- Statistiques globales
- Tableau comparatif des 3 modèles

### Page 2 : Classification Revenu 💰

**Entrées (29 paramètres) :**
- **Démographie** : Population, % Hommes/Femmes, ethnies
- **Économie** : Revenu per capita, pauvreté, professions
- **Transport** : Modes de transport, temps de trajet

**Sortie :**
- ✅ Prédiction : Revenu > 50K$ ou ≤ 50K$
- 📊 Probabilités par classe
- 💡 Interprétation détaillée

**Exemple d'utilisation :**
1. Ajustez les sliders pour définir une zone
2. Cliquez sur "Prédire la Classe de Revenu"
3. Consultez le résultat et les probabilités
4. Analysez l'interprétation

### Page 3 : Consommation Voiture 🚗

**Entrées (7 paramètres) :**
- Nombre de cylindres (3, 4, 5, 6, 8)
- Cylindrée (50-500 cu.in)
- Puissance (40-250 HP)
- Poids (1500-5500 lbs)
- Accélération (8-25 sec)
- Année du modèle (70-82)
- Origine (USA, Europe, Japon)

**Sortie :**
- 🚗 Consommation prédite (MPG)
- ⛽ Conversion en L/100km
- 📊 Comparaison avec moyenne de l'année
- 💡 Économie/Surcoût estimé

**Exemple d'utilisation :**
1. Sélectionnez les caractéristiques de la voiture
2. Cliquez sur "Prédire la Consommation"
3. Comparez avec la moyenne de l'époque
4. Lisez les recommandations

### Page 4 : Prix Immobilier 🏡

**Entrées (8 paramètres) :**
- Revenu médian du quartier
- Âge de la maison
- Nombre de pièces/chambres
- Population du quartier
- Occupation moyenne
- **Latitude/Longitude** (avec préréglages de villes)

**Sortie :**
- 🏠 Prix prédit (en dollars)
- 💵 Prix par sqft
- 📍 Carte interactive avec localisation
- 📊 Comparaison régionale
- 💡 Analyse prix/revenu

**Exemple d'utilisation :**
1. Sélectionnez une ville (San Francisco, LA, etc.)
2. Ajustez les caractéristiques
3. Cliquez sur "Prédire le Prix"
4. Visualisez sur la carte
5. Consultez les recommandations d'achat

### Page 5 : Comparaison 📊

- Tableau comparatif des 3 modèles
- Graphiques de performance
- Points forts et défis de chaque modèle
- Recommandations d'utilisation

### Page 6 : À propos ℹ️

- Contexte académique
- Technologies utilisées
- Méthodologie
- Résultats clés
- Améliorations futures

---

## 🎨 PERSONNALISATION

### Modifier les Couleurs

Dans le fichier `app_streamlit.py`, section CSS :

```python
st.markdown("""
    <style>
    h1 {
        color: #FF6B6B;  # ← Modifiez ici
    }
    h2 {
        color: #4ECDC4;  # ← Modifiez ici
    }
    </style>
""", unsafe_allow_html=True)
```

### Ajouter un Logo

Après `st.set_page_config()` :

```python
st.image("logo.png", width=200)
```

### Modifier le Titre

```python
st.set_page_config(
    page_title="Votre Titre",  # ← Modifiez ici
    page_icon="🎯",            # ← Modifiez ici
)
```

---

## 📊 CAPTURES D'ÉCRAN (Exemples)

### Page Accueil
- Statistiques en cartes métriques
- Tableau comparatif des 3 modèles
- Navigation claire

### Page Prédiction
- Sliders interactifs pour les entrées
- Bouton coloré "Prédire"
- Résultats avec graphiques Plotly
- Interprétations détaillées

### Page Comparaison
- Graphiques barres comparatifs
- Analyse côte à côte
- Recommandations d'usage

---

## ⚡ OPTIMISATIONS

### Cache des Modèles

Pour améliorer les performances, ajoutez du caching :

```python
@st.cache_resource
def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

model = load_model('census.pkl')
```

### Chargement Asynchrone

Pour de grosses données :

```python
@st.cache_data
def load_data():
    return pd.read_csv('big_dataset.csv')
```

---

## 🐛 DÉPANNAGE

### Problème : "ModuleNotFoundError: No module named 'streamlit'"
**Solution :**
```bash
pip install streamlit
```

### Problème : "FileNotFoundError: census.pkl not found"
**Solution :**
- Assurez-vous que les fichiers .pkl sont dans le même dossier
- Exécutez d'abord les scripts partie1/2/3 pour générer les modèles

### Problème : "Port 8501 already in use"
**Solution :**
```bash
streamlit run app_streamlit.py --server.port 8502
```

### Problème : L'application ne s'ouvre pas dans le navigateur
**Solution :**
- Ouvrez manuellement : http://localhost:8501
- Vérifiez le firewall
- Essayez : `streamlit run app_streamlit.py --server.headless false`

### Problème : Graphiques Plotly ne s'affichent pas
**Solution :**
```bash
pip install --upgrade plotly
```

---

## 🌐 DÉPLOIEMENT EN LIGNE

### Option 1 : Streamlit Cloud (GRATUIT)

1. Créez un compte sur [share.streamlit.io](https://share.streamlit.io)
2. Connectez votre repo GitHub
3. Déployez en 1 clic !

**Fichiers nécessaires pour le déploiement :**
```
repo/
├── app_streamlit.py
├── requirements.txt
├── *.pkl (modèles)
└── README.md
```

### Option 2 : Heroku

```bash
# Créer Procfile
echo "web: streamlit run app_streamlit.py --server.port $PORT" > Procfile

# Déployer
git push heroku main
```

### Option 3 : Docker

```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app_streamlit.py"]
```

---

## 📝 COMMANDES UTILES

### Lancer l'app
```bash
streamlit run app_streamlit.py
```

### Lancer sur un port spécifique
```bash
streamlit run app_streamlit.py --server.port 8502
```

### Mode développement (auto-reload)
```bash
streamlit run app_streamlit.py --server.runOnSave true
```

### Désactiver le message "Made with Streamlit"
```bash
streamlit run app_streamlit.py --server.showErrorDetails false
```

### Configuration complète
Créer `.streamlit/config.toml` :
```toml
[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
port = 8501
headless = true
```

---

## 🎓 POUR VOTRE RAPPORT

### Ce qu'il faut mentionner :

1. **Déploiement réussi** avec Streamlit
2. **Interface interactive** avec 6 pages
3. **3 modèles** déployés et fonctionnels
4. **Visualisations** Plotly interactives
5. **Expérience utilisateur** optimisée

### Captures d'écran à inclure :

- Page d'accueil
- Une prédiction pour chaque modèle
- Graphiques interactifs
- Page de comparaison

### Points techniques à expliquer :

- Pourquoi Streamlit (facilité, rapidité)
- Architecture de l'application
- Gestion des modèles sérialisés
- Interactivité avec les widgets
- Visualisations dynamiques

---

## ✅ CHECKLIST DE DÉPLOIEMENT

Avant de démontrer votre app :

- [ ] Tous les modèles .pkl sont présents
- [ ] L'application démarre sans erreur
- [ ] Les 3 modèles font des prédictions
- [ ] Les graphiques s'affichent correctement
- [ ] La navigation fonctionne
- [ ] Les cartes (Partie 3) fonctionnent
- [ ] Le design est professionnel
- [ ] Pas de messages d'erreur dans la console

---

## 🎉 CONCLUSION

Votre application Streamlit est maintenant **prête** ! 

**Avantages :**
- ✅ Interface professionnelle
- ✅ Déploiement en 1 commande
- ✅ Prédictions en temps réel
- ✅ Visualisations interactives
- ✅ Facile à partager (URL)

**Prochaines étapes :**
1. Testez toutes les fonctionnalités
2. Prenez des captures d'écran
3. Intégrez dans votre rapport
4. (Optionnel) Déployez en ligne sur Streamlit Cloud

---

**🚀 Commande pour démarrer :**
```bash
streamlit run app_streamlit.py
```

**Bonne démonstration ! 🎓**
