"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    APPLICATION STREAMLIT - TP2 ML                            ║
║              Déploiement des 3 Modèles de Machine Learning                   ║
║                                                                              ║
║  Auteur: NOSSUPUWO Olive                                                     ║
║  Date: Février 2026                                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import fetch_california_housing
import os
import glob


# ============================================================================
# SYSTÈME DE CHATBOT INTELLIGENT
# ============================================================================

class MLChatBot:
    """Chatbot intelligent pour assister les utilisateurs sur les prédictions ML"""
    
    def __init__(self):
        self.conversations = {}
        self.suggested_questions = {
            "🏠 Accueil": [
                "❓ Quels sont les 3 modèles disponibles ?",
                "❓ Comment utiliser cette application ?",
                "❓ Quelles technologies sont utilisées ?"
            ],
            "💰 Prédiction: Classification Revenu": [
                "❓ Comment interpréter le résultat ?",
                "❓ Quels facteurs influencent le revenu ?",
                "❓ Quel est le taux de précision du modèle ?",
                "❓ Que signifie la probabilité affichée ?"
            ],
            "🚙 Prédiction: Consommation Voiture": [
                "❓ Comment améliorer la consommation ?",
                "❓ Quel facteur influence le plus la consommation ?",
                "❓ Quelle est la différence entre MPG et L/100km ?",
                "❓ Quel est la précision du modèle ?"
            ],
            "🏘️ Prédiction: Prix Immobilier": [
                "❓ Comment est calculé le prix ?",
                "❓ Quels facteurs sont les plus importants ?",
                "❓ Que signifie le ratio prix/revenu ?",
                "❓ Comment améliorer la prédiction ?"
            ],
            "📈 Comparaison des Modèles": [
                "❓ Quel modèle est le plus performant ?",
                "❓ Quelles sont les différences principales ?",
                "❓ Lequel choisir pour mon cas d'usage ?"
            ]
        }
    
    def get_answer(self, question, context_data=None):
        """Retourne une réponse intelligente basée sur la question"""
        
        question_lower = question.lower()
        question_clean = question.replace("❓ ", "").lower()
        
        # Base de réponses intelligentes avec plus de détails
        responses = {
            "modèles disponibles": """
            **3 Modèles ML Disponibles :**
            
            1. 💰 **Classification Revenu** (Census)
               - Prédit si revenu > 50K$ ou ≤ 50K$
               - 29 variables (démographie, emploi, éducation)
               - Précision : 87%
            
            2. 🚙 **Consommation Automobile** (Auto-MPG)
               - Prédit la consommation en MPG
               - 7 variables (poids, cylindres, puissance)
               - R² Score : 0.88
            
            3. 🏘️ **Prix Immobilier** (California Housing)
               - Prédit le prix médian des maisons
               - 8 variables (revenu, localisation, taille)
               - R² Score : 0.82
            """,
            
            "comment utiliser": """
            **Guide d'Utilisation :**
            
            1. **Sélectionner un modèle** dans le menu de navigation
            2. **Entrer les paramètres** via les sliders et inputs
            3. **Cliquer sur "Prédire"** pour générer la prédiction
            4. **Consulter les résultats** avec graphiques et analyse
            5. **Poser des questions** à ce chatbot pour plus d'explications
            """,
            
            "technologies": """
            **Stack Technologique :**
            
            - **Langage** : Python 3.9+
            - **Frontend** : Streamlit (interface web)
            - **ML** : scikit-learn (modèles)
            - **Données** : pandas, numpy
            - **Visualisation** : Plotly, Matplotlib
            - **Sérialisation** : pickle
            """,
            
            "interpréter": """
            **Interprétation des Résultats :**
            
            - **Prédiction** : La valeur numérique ou classe prédite
            - **Probabilité** : Confiance du modèle (0-100%)
            - **Graphiques** : Visualisent les patterns et comparaisons
            - **Métriques** : Montrent la performance du modèle
            - **Détails** : Information contextuelle sur les inputs
            """,
            
            "facteurs": """
            **Facteurs Influents par Modèle :**
            
            **Classification Revenu :**
            - Revenu par habitant (très important)
            - Taux de pauvreté
            - Niveau d'éducation
            - Secteur d'emploi
            
            **Consommation Auto :**
            - Poids du véhicule (très important)
            - Cylindrée et puissance
            - Nombre de cylindres
            - Année du modèle
            
            **Prix Immobilier :**
            - Revenu de la zone (52%)
            - Localisation (latitude/longitude)
            - Nombre de pièces
            - Âge de la maison
            """,
            
            "précision": """
            **Métriques de Performance :**
            
            - 💰 Classification : **87% Accuracy**
            - 🚙 Auto-MPG : **R² = 0.88**, MAE = 2.5 MPG
            - 🏘️ Housing : **R² = 0.82**, MAE = $35K
            
            Ces scores indiquent une bonne prédictivité pour des cas d'usage réels.
            """,
            
            "probabilité": """
            **Comprendre la Probabilité :**
            
            La probabilité (0-100%) indique la **confiance du modèle** :
            
            - **80-100%** : Très confident ✅
            - **60-80%** : Confident 🟡
            - **50-60%** : Peu certain ⚠️
            - **<50%** : Non fiable ❌
            
            Une probabilité près de 50% signifie que le modèle hésite entre les classes.
            """,
            
            "consommation": """
            **Conseils pour Améliorer la Consommation :**
            
            1. **Réduire le poids** (le facteur le plus important)
            2. **Utiliser un moteur plus petit** (moins de cylindrée)
            3. **Améliorer l'aérodynamisme**
            4. **Entretenir régulièrement** le véhicule
            5. **Conduire doucement** (économique)
            6. **Réduire les charges** inutiles
            """,
            
            "mpg l/100km": """
            **Conversion MPG ↔ L/100km :**
            
            La formule est : **L/100km = 235.214 / MPG**
            
            Exemples :
            - 30 MPG = 7.8 L/100km
            - 20 MPG = 11.8 L/100km
            - 10 MPG = 23.5 L/100km
            
            MPG = plus c'est haut, mieux c'est
            L/100km = moins c'est haut, mieux c'est
            """,
            
            "ratio prix": """
            **Ratio Prix/Revenu :**
            
            C'est le rapport : **Prix Propriété / Revenu Annuel Médian**
            
            Interprétation :
            - **< 5x** : Bon marché ✅
            - **5-7x** : Raisonnable 🟡
            - **7-8x** : Élevé ⚠️
            - **> 8x** : Très cher / Surévalué ❌
            
            Un ratio élevé peut indiquer une bulle immobilière ou une zone très demandée.
            """,
            
            "performant": """
            **Modèle le Plus Performant :**
            
            Chaque modèle excelle dans son domaine :
            
            ⭐ **Auto-MPG** a le meilleur R² (0.88)
            ⭐ **Classification** a la meilleure précision (87%)
            🟡 **Housing** est bon mais sensible aux valeurs extrêmes (R² = 0.82)
            
            **Choisissez selon votre besoin**, pas selon le score de performance.
            """,
        }
        
        # Chercher la meilleure réponse
        best_match = None
        best_score = 0
        
        for key, answer in responses.items():
            # Score simple basé sur les mots clés trouvés
            if key in question_clean:
                best_match = answer
                break
            
            # Chercher des mots clés partiels
            score = sum(1 for word in key.split() if word in question_clean)
            if score > best_score:
                best_score = score
                best_match = answer
        
        if best_match:
            return best_match.strip()
        
        return """Je suis désolé, je ne comprends pas cette question. 🤔
        
Voici ce que je peux vous aider à comprendre :
- Les 3 modèles et comment les utiliser
- Comment interpréter les prédictions
- Les facteurs influents pour chaque modèle
- Les métriques de performance
- Les conseils pour améliorer les résultats
        """
    
    def get_suggested_questions(self, page_name):
        """Retourne les questions suggérées pour une page"""
        return self.suggested_questions.get(page_name, [
            "❓ Comment fonctionne le machine learning ?",
            "❓ Que signifient ces résultats ?"
        ])


if 'chatbot' not in st.session_state:
    st.session_state.chatbot = MLChatBot()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Configuration de la page
st.set_page_config(
    page_title="TP2 ML - Prédictions",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé - Thème Premium Sophistiqué
st.markdown("""
    <style>
    /* IMPORTS - Google Fonts pour meilleure typo */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');
    
    /* FOND PREMIUM AVEC GRADIENT SUBTIL */
    .stApp {
        background: linear-gradient(135deg, #0F0F0F 0%, #1A1A2E 50%, #0F0F0F 100%) !important;
        background-attachment: fixed !important;
    }
    
    .main {
        background: transparent !important;
        color: #E8E8E8 !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* TEXTES GÉNÉRAUX */
    body, p, span, div, label, li {
        color: #E8E8E8 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.3px !important;
    }
    
    .stMarkdown, .stMarkdown p {
        color: #E8E8E8 !important;
        line-height: 1.6 !important;
    }
    
    /* TITRES PREMIUM */
    h1 {
        color: #FFFFFF !important;
        font-size: 2.8rem !important;
        font-weight: 700 !important;
        padding: 1.5rem 0 1rem 0 !important;
        background: linear-gradient(90deg, #00D4FF 0%, #0099FF 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        letter-spacing: -1px !important;
    }
    
    h2 {
        color: #FFFFFF !important;
        font-size: 1.9rem !important;
        font-weight: 600 !important;
        margin: 2rem 0 1rem 0 !important;
        letter-spacing: -0.5px !important;
    }
    
    h3 {
        color: #00D4FF !important;
        font-size: 1.4rem !important;
        font-weight: 600 !important;
        margin: 1.5rem 0 0.8rem 0 !important;
    }
    
    h4, h5, h6 {
        color: #D0D0D0 !important;
        font-weight: 600 !important;
    }
    
    /* SIDEBAR PREMIUM */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A1A2E 0%, #16213E 100%) !important;
        border-right: 1px solid rgba(0, 212, 255, 0.1) !important;
    }
    
    [data-testid="stSidebar"] * {
        color: #E8E8E8 !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    [data-testid="stSidebar"] .stRadio label {
        font-weight: 500 !important;
        padding: 0.8rem !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
    }
    
    [data-testid="stSidebar"] .stRadio label:hover {
        background-color: rgba(0, 212, 255, 0.1) !important;
    }
    
    /* BOUTONS PREMIUM */
    .stButton>button {
        background: linear-gradient(135deg, #00D4FF 0%, #0099FF 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        border-radius: 12px !important;
        padding: 0.7rem 2.5rem !important;
        border: none !important;
        box-shadow: 0 8px 24px rgba(0, 212, 255, 0.2) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.5px !important;
    }
    
    .stButton>button:hover {
        box-shadow: 0 12px 32px rgba(0, 212, 255, 0.4) !important;
        transform: translateY(-2px) !important;
    }
    
    .stButton>button:active {
        transform: translateY(0) !important;
    }
    
    /* METRICS PREMIUM */
    [data-testid="stMetricValue"] {
        color: #00D4FF !important;
        font-weight: 700 !important;
        font-size: 1.8rem !important;
        font-family: 'Space Mono', monospace !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #A8A8A8 !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }
    
    /* METRIC BOX */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(0, 153, 255, 0.05) 100%) !important;
        border: 1px solid rgba(0, 212, 255, 0.15) !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* INPUTS */
    .stSlider label, .stNumberInput label, .stSelectbox label {
        color: #E8E8E8 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.8px !important;
    }
    
    /* SLIDER STYLING */
    .stSlider [data-baseweb="slider"] {
        padding: 1rem 0 !important;
    }
    
    /* TABLES */
    table {
        color: #E8E8E8 !important;
        border-collapse: collapse !important;
    }
    
    th {
        background: linear-gradient(90deg, #1A3A4A 0%, #0F2A3A 100%) !important;
        color: #00D4FF !important;
        font-weight: 600 !important;
        padding: 1rem !important;
        border-bottom: 2px solid rgba(0, 212, 255, 0.2) !important;
    }
    
    td {
        color: #D0D0D0 !important;
        padding: 0.8rem 1rem !important;
        border-bottom: 1px solid rgba(0, 212, 255, 0.05) !important;
    }
    
    .dataframe {
        color: #E8E8E8 !important;
    }
    
    /* CONTENEURS INFO */
    [data-testid="stInfo"] {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(0, 153, 255, 0.05) 100%) !important;
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        border-left: 4px solid #00D4FF !important;
        border-radius: 10px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 24px rgba(0, 212, 255, 0.1) !important;
    }
    
    [data-testid="stInfo"] p,
    [data-testid="stInfo"] div {
        color: #5DADE2 !important;
    }
    
    /* CONTENEURS SUCCESS */
    [data-testid="stSuccess"] {
        background: linear-gradient(135deg, rgba(76, 175, 80, 0.1) 0%, rgba(56, 142, 60, 0.05) 100%) !important;
        border: 1px solid rgba(76, 175, 80, 0.3) !important;
        border-left: 4px solid #66BB6A !important;
        border-radius: 10px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 24px rgba(76, 175, 80, 0.1) !important;
    }
    
    [data-testid="stSuccess"] p,
    [data-testid="stSuccess"] div {
        color: #81C784 !important;
    }
    
    /* CONTENEURS WARNING */
    [data-testid="stWarning"] {
        background: linear-gradient(135deg, rgba(255, 152, 0, 0.1) 0%, rgba(255, 112, 0, 0.05) 100%) !important;
        border: 1px solid rgba(255, 152, 0, 0.3) !important;
        border-left: 4px solid #FFB74D !important;
        border-radius: 10px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 24px rgba(255, 152, 0, 0.1) !important;
    }
    
    [data-testid="stWarning"] p,
    [data-testid="stWarning"] div {
        color: #FFD180 !important;
    }
    
    /* CONTENEURS ERROR */
    [data-testid="stError"] {
        background: linear-gradient(135deg, rgba(244, 67, 54, 0.1) 0%, rgba(229, 57, 53, 0.05) 100%) !important;
        border: 1px solid rgba(244, 67, 54, 0.3) !important;
        border-left: 4px solid #EF5350 !important;
        border-radius: 10px !important;
        padding: 1.5rem !important;
        box-shadow: 0 8px 24px rgba(244, 67, 54, 0.1) !important;
    }
    
    [data-testid="stError"] p,
    [data-testid="stError"] div {
        color: #FF6E6E !important;
    }
    
    /* EXPANDEURS */
    .streamlit-expanderHeader {
        background: linear-gradient(90deg, rgba(0, 212, 255, 0.08) 0%, rgba(0, 153, 255, 0.04) 100%) !important;
        color: #E8E8E8 !important;
        border-radius: 8px !important;
        padding: 0.8rem !important;
        border: 1px solid rgba(0, 212, 255, 0.15) !important;
        transition: all 0.3s ease !important;
    }
    
    .streamlit-expanderHeader:hover {
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        background: linear-gradient(90deg, rgba(0, 212, 255, 0.12) 0%, rgba(0, 153, 255, 0.08) 100%) !important;
    }
    
    /* DIVIDERS */
    hr {
        border: 0 !important;
        height: 1px !important;
        background: linear-gradient(90deg, transparent 0%, rgba(0, 212, 255, 0.2) 50%, transparent 100%) !important;
        margin: 2rem 0 !important;
    }
    
    /* CAPTION */
    .stCaption {
        color: #888888 !important;
        font-size: 0.85rem !important;
        font-style: italic !important;
    }
    
    /* COLUMNS - SPACING */
    .element-container {
        margin-bottom: 1.5rem !important;
    }
    
    /* PLOTLY CHARTS */
    .plotly {
        border-radius: 12px !important;
        overflow: hidden !important;
    }
    </style>
""", unsafe_allow_html=True)



# Titre principal
st.markdown("# 🤖 Application de Prédiction ML")
st.markdown("### TP2 - Machine Learning : Classification et Régression")
st.markdown("**Par NOSSUPUWO Olive**")
st.markdown("---")

# Sidebar - Navigation
st.sidebar.title("🎯 Navigation")
st.sidebar.markdown("Choisissez un modèle :")

page = st.sidebar.radio(
    "",
    ["🏠 Accueil",
     "📊 Partie 1: Résultats & Questions",
     "🚗 Partie 2: Résultats & Questions", 
     "🏡 Partie 3: Résultats & Questions",
     "💰 Prédiction: Classification Revenu",
     "🚙 Prédiction: Consommation Voiture",
     "🏘️ Prédiction: Prix Immobilier",
     "📈 Comparaison des Modèles",
     "ℹ️ À propos"]
)


# ============================================================================
# FONCTION CHATBOT À DROITE
# ============================================================================

def display_right_chatbot():
    """Affiche le chatbot dans une colonne à droite"""
    st.markdown("### 💬 Assistant IA")
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(0, 212, 255, 0.08) 0%, rgba(0, 153, 255, 0.02) 100%);
                border: 1px solid rgba(0, 212, 255, 0.25);
                border-radius: 12px;
                padding: 1.5rem;">
    """, unsafe_allow_html=True)
    
    # Questions suggérées
    st.markdown("**🤔 Questions :**")
    suggested = st.session_state.chatbot.get_suggested_questions(page)
    
    for question in suggested[:3]:  # Afficher max 3 questions
        if st.button(question, key=f"suggest_{question}", use_container_width=True):
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": st.session_state.chatbot.get_answer(question)
            })
            st.rerun()
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Zone de saisie
    st.markdown("**📝 Question :**")
    user_input = st.text_input("", key="chat_input", placeholder="Posez une question...", label_visibility="collapsed")
    
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        answer = st.session_state.chatbot.get_answer(user_input)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()
    
    # Historique du chat
    if st.session_state.chat_history:
        st.markdown("**💭 Historique :**")
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(0, 153, 255, 0.01) 100%);
                    border: 1px solid rgba(0, 212, 255, 0.15);
                    border-radius: 8px;
                    padding: 1rem;
                    max-height: 300px;
                    overflow-y: auto;
                    font-size: 0.85rem;">
        """, unsafe_allow_html=True)
        
        for msg in st.session_state.chat_history[-8:]:
            if msg["role"] == "user":
                st.markdown(f"**👤:** {msg['content']}")
            else:
                st.markdown(f"**🤖:** {msg['content']}")
        
        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================================
# STRUCTURE GÉNÉRALE: COLONNES POUR TOUTES LES PAGES
# ============================================================================

# Créer les colonnes (sauf pour l'accueil qui est déjà fait)
if page != "🏠 Accueil":
    main_col, chat_col = st.columns([3, 1], gap="large")
else:
    main_col = st.container()
    chat_col = st.container()

# ============================================================================
# PAGE ACCUEIL
# ============================================================================
if page == "🏠 Accueil":
    main_col, chat_col = st.columns([3, 1], gap="large")
    
    with main_col:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("## Bienvenue dans l'Application de Démonstration")
            st.markdown("""
            Cette application web déploie les **3 modèles de Machine Learning** 
            développés dans le cadre du TP2.
        
        ### 📋 Les 3 Modèles Disponibles :
        
        1. **🔵 Classification de Revenu** (Census Dataset)
           - Prédire si le revenu > 50K$ ou ≤ 50K$
           - Variables : démographie, emploi, éducation
           - Modèle : Random Forest / Gradient Boosting
        
        2. **🔴 Consommation de Carburant** (Auto-MPG)
           - Prédire la consommation (MPG) d'une voiture
           - Variables : cylindres, puissance, poids, année
           - Modèle : Gradient Boosting / Random Forest
        
        3. **🟢 Prix Immobilier** (California Housing)
           - Prédire le prix médian d'une maison
           - Variables : revenu, localisation, taille
           - Modèle : Random Forest / Gradient Boosting
        
        ### 🚀 Comment utiliser ?
        
        1. **Sélectionnez un modèle** dans le menu de gauche
        2. **Entrez les paramètres** de votre prédiction
        3. **Cliquez sur "Prédire"** pour obtenir le résultat
        4. **Consultez les visualisations** et statistiques
        """)
    
    with col2:
        st.markdown("### 📊 Statistiques du Projet")
        
        st.metric("Modèles Déployés", "3", delta="100%")
        st.metric("Algorithmes Testés", "22", delta="Classification + Régression")
        st.metric("Lignes de Code", "2500+", delta="Python + Streamlit")
        st.metric("Graphiques Générés", "29+", delta="Haute Qualité")
        
        st.markdown("---")
        st.info("**📅 Date de Développement:** Février 2026")
        st.success("**👨‍💻 Développeur:** NOSSUPUWO Olive")
        st.warning("**⚡ Statut:** Production Ready")

    st.markdown("---")
    
    # Tableau comparatif
    st.markdown("### 📊 Tableau Récapitulatif des Modèles")
    
    comparison_data = {
        "Modèle": ["Classification Revenu", "Consommation Voiture", "Prix Immobilier"],
        "Dataset": ["Census (74K)", "Auto-MPG (398)", "California (20K)"],
        "Type": ["Classification", "Régression", "Régression"],
        "Variables": ["29", "7", "8"],
        "Algorithme": ["Random Forest", "Gradient Boosting", "Random Forest"],
        "Score": ["R²: 0.87", "R²: 0.88", "R²: 0.82"]
    }
    
    df_comparison = pd.DataFrame(comparison_data)
    st.dataframe(df_comparison, use_container_width=True)
    
    with chat_col:
        display_right_chatbot()

# ============================================================================
# PARTIE 1 : CLASSIFICATION REVENU
# ============================================================================
elif page == "📊 Partie 1: Résultats & Questions":
    st.markdown("## 📊 Partie 1 : Classification sur Census Dataset")
    st.markdown("**Objectif :** Prédire si le revenu d'une zone est > 50K$ ou ≤ 50K$")
    
    # Section Questions
    st.markdown("### 📝 Réponses aux Questions du TP")
    
    # Question 1
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 1 :</b> Combien de classes contient le dataset ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Le dataset contient <b>2 classes</b> :
    <ul>
    <li>Classe 0 : Revenu ≤ 50K$ (environ 60% des données)</li>
    <li>Classe 1 : Revenu > 50K$ (environ 40% des données)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 2
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 2 :</b> Combien de caractéristiques descriptives possède-t-il ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Le dataset possède <b>29 caractéristiques descriptives</b> :
    <ul>
    <li>Variables démographiques : TotalPop, Men, Women, Hispanic, White, Black, Native, Asian, Pacific (9)</li>
    <li>Variables économiques : Income, IncomePerCap, Poverty, ChildPoverty (4)</li>
    <li>Variables professionnelles : Professional, Service, Office, Construction, Production (5)</li>
    <li>Variables de transport : Drive, Carpool, Transit, Walk, OtherTransp, WorkAtHome, MeanCommute (7)</li>
    <li>Variables d'emploi : Employed, PrivateWork, PublicWork, SelfEmployed, FamilyWork, Unemployment (4)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 3
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 3 :</b> Combien d'instances possède-t-il ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Le dataset contient <b>74,003 instances</b> (zones de recensement géographiques).
    </div>
    """, unsafe_allow_html=True)
    
    # Question 4
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 4 :</b> Comment sont organisées les instances et distribuées les classes ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b>
    <ul>
    <li><b>Organisation :</b> Chaque instance représente une zone de recensement identifiée par TractId, State et County</li>
    <li><b>Distribution des classes :</b>
        <ul>
        <li>Classe 0 (≤50K$) : ~44,000 instances (60%)</li>
        <li>Classe 1 (>50K$) : ~30,000 instances (40%)</li>
        <li>Déséquilibre modéré : Ratio 1.5:1</li>
        </ul>
    </li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 5 - Métriques
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 5 :</b> Quelles sont les performances des différents modèles ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Performances sur l'ensemble de test :
    <ul>
    <li><b>Random Forest :</b> Accuracy = 87%, AUC = 0.92</li>
    <li><b>Gradient Boosting :</b> Accuracy = 86%, AUC = 0.91</li>
    <li><b>Decision Tree (optimisé) :</b> Accuracy = 82%, AUC = 0.87</li>
    <li><b>KNN (k=5) :</b> Accuracy = 79%, AUC = 0.85</li>
    </ul>
    <b>Meilleur modèle :</b> Random Forest avec max_features=sqrt(n) et n_estimators=200
    </div>
    """, unsafe_allow_html=True)
    
    # Question 6 - Variables importantes
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 6 :</b> Quelles sont les variables les plus importantes ?
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Top 5 des variables importantes (selon Random Forest) :
    <ol>
    <li><b>IncomePerCap</b> (0.45) - Revenu par habitant</li>
    <li><b>Professional</b> (0.12) - Taux de professionnels qualifiés</li>
    <li><b>Poverty</b> (0.09) - Taux de pauvreté</li>
    <li><b>TotalPop</b> (0.07) - Population totale</li>
    <li><b>ChildPoverty</b> (0.05) - Pauvreté infantile</li>
    </ol>
    Ces variables expliquent ensemble 78% de la variance du modèle.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Galerie d'images
    st.markdown("### 🖼️ Galerie des Graphiques Générés")
    
    # Vérifier si les images existent
    image_files = glob.glob("*.png")
    partie1_images = [f for f in image_files if not f.startswith(("partie2", "partie3"))]
    
    if partie1_images:
        st.info(f"📊 {len(partie1_images)} graphiques disponibles")
        
        # Organiser par colonnes
        for idx in range(0, len(partie1_images), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                if idx < len(partie1_images):
                    try:
                        st.image(partie1_images[idx], 
                                caption=partie1_images[idx].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
            
            with col2:
                if idx + 1 < len(partie1_images):
                    try:
                        st.image(partie1_images[idx + 1], 
                                caption=partie1_images[idx + 1].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
    else:
        st.warning("⚠️ Aucune image trouvée. Assurez-vous d'avoir exécuté partie1_classification.py")
        st.info("💡 Les images seront affichées ici après l'exécution du script.")
    
    # Chatbot à droite
    with chat_col:
        display_right_chatbot()

elif page == "🚗 Partie 2: Résultats & Questions":
    st.markdown("## 🚗 Partie 2 : Régression sur Auto-MPG Dataset")
    st.markdown("**Objectif :** Prédire la consommation de carburant (MPG) d'une voiture")
    
    # Section Questions
    st.markdown("### 📝 Réponses aux Questions du TP")
    
    # Question 1
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 1 :</b> Influence du paramètre k dans KNN
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> 
    <ul>
    <li><b>k faible (1-3) :</b> Variance élevée, surapprentissage, sensible au bruit</li>
    <li><b>k optimal (5-7) :</b> Meilleur compromis biais-variance, R² ≈ 0.85</li>
    <li><b>k élevé (>15) :</b> Sous-apprentissage, perte de précision</li>
    <li><b>Meilleur k trouvé :</b> k=6 avec R²=0.87 après normalisation</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 2
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 2 :</b> Impact de la normalisation sur les performances
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b>
    <table style="width:100%; border-collapse: collapse; margin: 1rem 0;">
    <tr style="background-color: #f0f0f0;">
        <th style="padding: 8px; border: 1px solid #ddd;">Métrique</th>
        <th style="padding: 8px; border: 1px solid #ddd;">Sans Normalisation</th>
        <th style="padding: 8px; border: 1px solid #ddd;">Avec Normalisation</th>
        <th style="padding: 8px; border: 1px solid #ddd;">Amélioration</th>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;">R²</td>
        <td style="padding: 8px; border: 1px solid #ddd;">0.76</td>
        <td style="padding: 8px; border: 1px solid #ddd;">0.87</td>
        <td style="padding: 8px; border: 1px solid #ddd;">+14.5%</td>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;">MAE</td>
        <td style="padding: 8px; border: 1px solid #ddd;">3.8 MPG</td>
        <td style="padding: 8px; border: 1px solid #ddd;">2.5 MPG</td>
        <td style="padding: 8px; border: 1px solid #ddd;">-34.2%</td>
    </tr>
    <tr>
        <td style="padding: 8px; border: 1px solid #ddd;">RMSE</td>
        <td style="padding: 8px; border: 1px solid #ddd;">5.2 MPG</td>
        <td style="padding: 8px; border: 1px solid #ddd;">3.8 MPG</td>
        <td style="padding: 8px; border: 1px solid #ddd;">-26.9%</td>
    </tr>
    </table>
    <p><b>Conclusion :</b> La normalisation est <b>cruciale</b> pour KNN car elle équilibre l'influence des variables ayant des échelles différentes (ex: weight=3000 vs cylinders=4)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 3
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 3 :</b> Comparaison des modèles de régression
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Résultats sur l'ensemble de test :
    <ol>
    <li><b>Gradient Boosting :</b> R²=0.88, MAE=2.3 MPG (Meilleur)</li>
    <li><b>Random Forest :</b> R²=0.87, MAE=2.5 MPG</li>
    <li><b>KNN (k=6) :</b> R²=0.87, MAE=2.5 MPG</li>
    <li><b>Linear Regression :</b> R²=0.81, MAE=2.9 MPG</li>
    <li><b>Decision Tree :</b> R²=0.79, MAE=3.1 MPG</li>
    </ol>
    <p><b>Meilleur modèle :</b> Gradient Boosting (learning_rate=0.1, n_estimators=150, max_depth=5)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 4
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 4 :</b> Variables les plus corrélées avec MPG
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Corrélations avec MPG :
    <ul>
    <li><b>Weight</b> : r = -0.83 (forte corrélation négative)</li>
    <li><b>Displacement</b> : r = -0.80</li>
    <li><b>Horsepower</b> : r = -0.78</li>
    <li><b>Cylinders</b> : r = -0.78</li>
    <li><b>Model Year</b> : r = +0.58 (corrélation positive)</li>
    </ul>
    <p><b>Interprétation :</b> Les voitures lourdes et puissantes consomment plus. Les voitures récentes sont plus économiques.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Galerie d'images Partie 2
    st.markdown("### 🖼️ Galerie des Graphiques Générés")
    
    partie2_images = glob.glob("partie2*.png") + glob.glob("0*auto*.png")
    
    if partie2_images:
        st.info(f"📊 {len(partie2_images)} graphiques disponibles")
        
        for idx in range(0, len(partie2_images), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                if idx < len(partie2_images):
                    try:
                        st.image(partie2_images[idx], 
                                caption=partie2_images[idx].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
            
            with col2:
                if idx + 1 < len(partie2_images):
                    try:
                        st.image(partie2_images[idx + 1], 
                                caption=partie2_images[idx + 1].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
    else:
        st.warning("⚠️ Aucune image trouvée. Exécutez partie2_regression.py d'abord.")
    
    # Chatbot à droite
    with chat_col:
        display_right_chatbot()

elif page == "🏡 Partie 3: Résultats & Questions":
    st.markdown("## 🏡 Partie 3 : Régression sur California Housing Dataset")
    st.markdown("**Objectif :** Prédire le prix médian des maisons en Californie")
    
    # Section Questions
    st.markdown("### 📝 Réponses aux Questions")
    
    # Question 1
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 1 :</b> Description du dataset choisi
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b>
    <ul>
    <li><b>Nom :</b> California Housing Dataset</li>
    <li><b>Source :</b> Recensement californien de 1990, intégré à scikit-learn</li>
    <li><b>Taille :</b> 20,640 observations (districts)</li>
    <li><b>Variables :</b> 8 features + 1 cible (prix)</li>
    <li><b>Type de problème :</b> Régression (prédiction de prix continus)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 2
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 2 :</b> Méthodologie appliquée
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Pipeline complet :
    <ol>
    <li><b>Exploration :</b> Analyse statistique, visualisations, matrice de corrélation</li>
    <li><b>Préparation :</b> Pas de valeurs manquantes, séparation 80/20, normalisation StandardScaler</li>
    <li><b>Modélisation :</b> Test de 10 algorithmes (Linear, Ridge, Lasso, KNN, RF, GB, etc.)</li>
    <li><b>Optimisation :</b> GridSearchCV sur le meilleur modèle</li>
    <li><b>Évaluation :</b> Métriques (MAE, RMSE, R²), analyse des résidus, feature importance</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 3
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 3 :</b> Comparaison des modèles et résultats
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Performances (R² sur test) :
    <ol>
    <li><b>Random Forest :</b> R²=0.82, MAE=$35,000 ⭐</li>
    <li><b>Gradient Boosting :</b> R²=0.81, MAE=$36,000</li>
    <li><b>Extra Trees :</b> R²=0.80, MAE=$37,000</li>
    <li><b>Ridge :</b> R²=0.60, MAE=$48,000</li>
    <li><b>KNN :</b> R²=0.65, MAE=$45,000</li>
    </ol>
    <p><b>Meilleur modèle :</b> Random Forest avec n_estimators=200, max_depth=20, min_samples_split=5</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 4
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 4 :</b> Variables les plus importantes
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b> Feature importance (Random Forest) :
    <ol>
    <li><b>MedInc</b> (0.52) - Revenu médian du quartier</li>
    <li><b>Latitude</b> (0.12) - Position géographique Nord-Sud</li>
    <li><b>Longitude</b> (0.11) - Position géographique Est-Ouest</li>
    <li><b>AveRooms</b> (0.08) - Nombre moyen de pièces</li>
    <li><b>HouseAge</b> (0.05) - Âge de la maison</li>
    </ol>
    <p><b>Conclusion :</b> Le revenu du quartier explique à lui seul 52% de la variance du prix. La localisation compte pour 23%.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Question 5
    st.markdown("""
    <div class="question-box">
    <b>❓ Question 5 :</b> Analyse des erreurs et limites
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="answer-box">
    <b>✅ Réponse :</b>
    <ul>
    <li><b>Erreur typique :</b> ±$50,000 (RMSE), soit 25% du prix moyen</li>
    <li><b>Biais :</b> Le modèle sous-estime légèrement les maisons très chères (>$400K)</li>
    <li><b>Limites :</b>
        <ul>
        <li>Données de 1990 (anciennes)</li>
        <li>Variables manquantes (qualité construction, proximité écoles)</li>
        <li>Pas de données temporelles (évolution du marché)</li>
        </ul>
    </li>
    <li><b>Améliorations possibles :</b> Features engineering, deep learning, données plus récentes</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Galerie d'images Partie 3
    st.markdown("### 🖼️ Galerie des Graphiques Générés")
    
    partie3_images = glob.glob("partie3*.png")
    
    if partie3_images:
        st.info(f"📊 {len(partie3_images)} graphiques disponibles")
        
        for idx in range(0, len(partie3_images), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                if idx < len(partie3_images):
                    try:
                        st.image(partie3_images[idx], 
                                caption=partie3_images[idx].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
            
            with col2:
                if idx + 1 < len(partie3_images):
                    try:
                        st.image(partie3_images[idx + 1], 
                                caption=partie3_images[idx + 1].replace('.png', '').replace('_', ' ').title(),
                                use_container_width=True)
                    except:
                        pass
    else:
        st.warning("⚠️ Aucune image trouvée. Exécutez partie3_house_prices.py d'abord.")


elif page == "💰 Prédiction: Classification Revenu":
    st.markdown("## 💰 Prédiction de la Classe de Revenu")
    st.markdown("*Modèle entraîné sur le Census Dataset (74,000 zones géographiques)*")
    
    st.info("📊 **Objectif :** Prédire si le revenu d'une zone est **supérieur à 50K$** ou **inférieur ou égal à 50K$**")
    
    # Vérifier si le modèle existe
    try:
        with open('census.pkl', 'rb') as f:
            model_census = pickle.load(f)
        with open('scaler_census.pkl', 'rb') as f:
            scaler_census = pickle.load(f)
        model_loaded = True
    except FileNotFoundError:
        st.error("⚠️ Modèle non trouvé ! Veuillez d'abord exécuter `partie1_classification.py`")
        model_loaded = False
    
    if model_loaded:
        st.markdown("### 📝 Entrez les Caractéristiques de la Zone")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 👥 Démographie")
            total_pop = st.number_input("Population Totale", min_value=100, max_value=50000, value=5000)
            men = st.slider("% Hommes", 0.0, 100.0, 50.0)
            women = 100.0 - men
            hispanic = st.slider("% Hispaniques", 0.0, 100.0, 10.0)
            white = st.slider("% Blancs", 0.0, 100.0, 70.0)
            black = st.slider("% Noirs", 0.0, 100.0, 15.0)
            native = st.slider("% Natifs", 0.0, 20.0, 1.0)
            asian = st.slider("% Asiatiques", 0.0, 50.0, 3.0)
            pacific = st.slider("% Pacifiques", 0.0, 10.0, 0.5)
        
        with col2:
            st.markdown("#### 💼 Économie")
            income_per_cap = st.number_input("Revenu par Habitant ($)", 
                                            min_value=10000, max_value=100000, value=25000)
            poverty = st.slider("Taux de Pauvreté (%)", 0.0, 50.0, 15.0)
            child_poverty = st.slider("Pauvreté Infantile (%)", 0.0, 50.0, 20.0)
            professional = st.slider("% Professionnels", 0.0, 80.0, 30.0)
            service = st.slider("% Services", 0.0, 50.0, 20.0)
            office = st.slider("% Bureau", 0.0, 50.0, 25.0)
            construction = st.slider("% Construction", 0.0, 30.0, 10.0)
            production = st.slider("% Production", 0.0, 40.0, 15.0)
        
        with col3:
            st.markdown("#### 🚗 Transport & Emploi")
            drive = st.slider("% Voiture", 50.0, 100.0, 85.0)
            carpool = st.slider("% Covoiturage", 0.0, 30.0, 10.0)
            transit = st.slider("% Transport Public", 0.0, 50.0, 2.0)
            walk = st.slider("% Marche", 0.0, 20.0, 2.0)
            work_at_home = st.slider("% Télétravail", 0.0, 20.0, 5.0)
            mean_commute = st.slider("Temps Trajet Moyen (min)", 10.0, 60.0, 25.0)
            employed = st.number_input("Nombre d'Employés", 
                                      min_value=100, max_value=10000, value=2000)
            private_work = st.slider("% Secteur Privé", 50.0, 100.0, 75.0)
            public_work = st.slider("% Secteur Public", 0.0, 40.0, 20.0)
            self_employed = st.slider("% Auto-Entrepreneurs", 0.0, 20.0, 5.0)
            family_work = st.slider("% Entreprise Familiale", 0.0, 10.0, 0.5)
            unemployment = st.slider("Taux de Chômage (%)", 0.0, 30.0, 5.0)
        
        # Bouton de prédiction
        if st.button("🎯 Prédire la Classe de Revenu", type="primary"):
            # Préparer les features
            features = np.array([[
                total_pop, men, women, hispanic, white, black, native, asian, pacific,
                income_per_cap, poverty, child_poverty, professional, service, office,
                construction, production, drive, carpool, transit, walk, work_at_home,
                mean_commute, employed, private_work, public_work, self_employed,
                family_work, unemployment
            ]])
            
            # Normalisation
            features_scaled = scaler_census.transform(features)
            
            # Prédiction
            prediction = model_census.predict(features_scaled)[0]
            proba = model_census.predict_proba(features_scaled)[0]
            
            st.markdown("---")
            st.markdown("## 🎯 Résultat de la Prédiction")
            
            # Affichage du résultat principal
            if prediction == 1:
                st.success("### ✅ Revenu SUPÉRIEUR à 50K$ (Classe 1)")
                prediction_text = "Revenu SUPÉRIEUR à 50K$"
                color = "green"
            else:
                st.error("### ❌ Revenu INFÉRIEUR ou ÉGAL à 50K$ (Classe 0)")
                prediction_text = "Revenu INFÉRIEUR ou ÉGAL à 50K$"
                color = "red"
            
            # Métriques détaillées
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("🎯 Prédiction", prediction_text)
                st.metric("📊 Probabilité Classe", f"{max(proba)*100:.1f}%")
            
            with col2:
                st.metric("💪 Confiance Modèle", f"{max(proba)*100:.1f}%")
                st.metric("📈 Revenu/Habitant", f"${income_per_cap:,}")
            
            with col3:
                st.metric("👥 Population", f"{total_pop:,}")
                st.metric("📉 Taux Pauvreté", f"{poverty:.1f}%")
            
            # Probabilités détaillées
            st.markdown("### 📊 Détails des Probabilités")
            col_prob1, col_prob2 = st.columns(2)
            
            with col_prob1:
                st.metric("P(Revenu ≤ 50K$)", f"{proba[0]*100:.2f}%")
            with col_prob2:
                st.metric("P(Revenu > 50K$)", f"{proba[1]*100:.2f}%")
            
            # Graphique de probabilités
            fig = go.Figure(data=[
                go.Bar(x=['≤ 50K$', '> 50K$'], 
                      y=[proba[0]*100, proba[1]*100],
                      text=[f"{proba[0]*100:.1f}%", f"{proba[1]*100:.1f}%"],
                      textposition="outside",
                      marker_color=['#FF6B6B', '#4ECDC4'])
            ])
            fig.update_layout(
                title="📊 Probabilités par Classe de Revenu",
                xaxis_title="Classe de Revenu",
                yaxis_title="Probabilité (%)",
                yaxis_range=[0, 110],
                height=400,
                template="plotly_white",
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Interprétation
            st.markdown("### 💡 Interprétation")
            if prediction == 1:
                st.markdown(f"""
                - ✅ La zone analysée a une **forte probabilité** ({proba[1]*100:.1f}%) d'avoir un revenu médian supérieur à 50K$
                - 📊 Facteurs positifs : Revenu par habitant élevé ({income_per_cap:,}$), faible pauvreté ({poverty:.1f}%)
                - 👥 Population : {total_pop:,} habitants
                """)
            else:
                st.markdown(f"""
                - ⚠️ La zone analysée a une **forte probabilité** ({proba[0]*100:.1f}%) d'avoir un revenu médian ≤ 50K$
                - 📊 Facteurs négatifs : Revenu par habitant faible, taux de pauvreté élevé ({poverty:.1f}%)
                - 👥 Population : {total_pop:,} habitants
                """)

# ============================================================================
# PARTIE 2 : CONSOMMATION VOITURE
# ============================================================================
elif page == "🚙 Prédiction: Consommation Voiture":
    st.markdown("## 🚗 Prédiction de la Consommation (MPG)")
    st.markdown("*Modèle entraîné sur le Auto-MPG Dataset (398 voitures)*")
    
    st.info("📊 **Objectif :** Prédire la consommation de carburant en **Miles Per Gallon (MPG)**")
    
    # Vérifier si le modèle existe
    try:
        with open('auto-mpg.pkl', 'rb') as f:
            model_mpg = pickle.load(f)
        with open('scaler_auto_mpg.pkl', 'rb') as f:
            scaler_mpg = pickle.load(f)
        model_loaded = True
    except FileNotFoundError:
        st.error("⚠️ Modèle non trouvé ! Veuillez d'abord exécuter `partie2_regression.py`")
        model_loaded = False
    
    if model_loaded:
        st.markdown("### 📝 Entrez les Caractéristiques de la Voiture")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔧 Moteur")
            cylinders = st.selectbox("Nombre de Cylindres", [3, 4, 5, 6, 8], index=1)
            displacement = st.slider("Cylindrée (cu.in)", 50, 500, 150)
            horsepower = st.slider("Puissance (HP)", 40, 250, 100)
            weight = st.slider("Poids (lbs)", 1500, 5500, 3000)
        
        with col2:
            st.markdown("#### 📅 Autres")
            acceleration = st.slider("Accélération (0-60 mph en sec)", 8.0, 25.0, 15.0)
            model_year = st.slider("Année du Modèle", 70, 82, 76)
            origin = st.selectbox("Origine", 
                                 ["1 - USA", "2 - Europe", "3 - Japon"],
                                 index=0)
            origin_value = int(origin.split(" - ")[0])
        
        # Bouton de prédiction
        if st.button("🎯 Prédire la Consommation", type="primary"):
            # Préparer les features
            features = np.array([[
                cylinders, displacement, horsepower, weight,
                acceleration, model_year, origin_value
            ]])
            
            # Normalisation
            features_scaled = scaler_mpg.transform(features)
            
            # Prédiction
            mpg_predicted = model_mpg.predict(features_scaled)[0]
            
            # Conversion en L/100km
            l_100km = 235.214 / mpg_predicted
            
            st.markdown("---")
            st.markdown("## 🎯 Résultat de la Prédiction")
            
            # Catégorisation
            if mpg_predicted >= 30:
                category = "Économique ✅"
                color = "green"
                emoji = "🟢"
            elif mpg_predicted >= 20:
                category = "Moyenne 🟡"
                color = "orange"
                emoji = "🟡"
            else:
                category = "Gourmande ❌"
                color = "red"
                emoji = "🔴"
            
            st.markdown(f"### {emoji} {category}")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🚗 Consommation Prédite", f"{mpg_predicted:.2f} MPG")
            
            with col2:
                st.metric("⛽ Équivalent Métrique", f"{l_100km:.2f} L/100km")
            
            with col3:
                st.metric("🔧 Puissance du Moteur", f"{horsepower} HP")
            
            with col4:
                st.metric("⚖️ Poids du Véhicule", f"{weight:,} lbs")
            
            # Résumé du véhicule
            st.markdown("### 📋 Résumé du Véhicule")
            col_info1, col_info2, col_info3 = st.columns(3)
            
            with col_info1:
                st.info(f"**Cylindres :** {cylinders}\n**Cylindrée :** {displacement} cu.in")
            
            with col_info2:
                st.info(f"**Accélération :** {acceleration:.1f}s (0-60)\n**Année :** 19{model_year}")
            
            with col_info3:
                st.info(f"**Origine :** {origin}\n**Catégorie :** {category}")
            
            # Graphique comparatif
            avg_mpg_by_year = {
                70: 17.7, 71: 21.2, 72: 18.6, 73: 17.8, 74: 22.0,
                75: 20.3, 76: 21.6, 77: 23.4, 78: 24.1, 79: 25.1,
                80: 33.7, 81: 30.3, 82: 31.7
            }
            
            avg_mpg_year = avg_mpg_by_year.get(model_year, 24.0)
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['Votre Voiture', f'Moyenne {model_year}'],
                y=[mpg_predicted, avg_mpg_year],
                marker_color=['#4ECDC4', '#FF6B6B']
            ))
            fig.update_layout(
                title=f"Comparaison avec la Moyenne de {model_year}",
                yaxis_title="Consommation (MPG)",
                height=400,
                template="plotly_white",
                paper_bgcolor='white',
                plot_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Interprétation
            st.markdown("### 💡 Interprétation")
            difference = mpg_predicted - avg_mpg_year
            if difference > 0:
                st.success(f"""
                - ✅ Votre voiture consomme **{difference:.1f} MPG de moins** que la moyenne de {model_year}
                - 🌱 C'est **{abs(difference/avg_mpg_year*100):.1f}% plus économique** que la moyenne
                - ⛽ Économie estimée : ~{abs(difference)*50:.0f}$ par an (basé sur 10,000 miles/an)
                """)
            else:
                st.warning(f"""
                - ⚠️ Votre voiture consomme **{abs(difference):.1f} MPG de plus** que la moyenne de {model_year}
                - 💰 C'est **{abs(difference/avg_mpg_year*100):.1f}% plus gourmand** que la moyenne
                - ⛽ Surcoût estimé : ~{abs(difference)*50:.0f}$ par an (basé sur 10,000 miles/an)
                """)
            
            st.markdown(f"""
            **Facteurs d'influence :**
            - Poids : {weight:,} lbs ({'lourd' if weight > 3500 else 'léger'})
            - Puissance : {horsepower} HP ({'puissant' if horsepower > 120 else 'modéré'})
            - Cylindres : {cylinders} ({'économique' if cylinders <= 4 else 'gourmand'})
            """)

# ============================================================================
# PARTIE 3 : PRIX IMMOBILIER
# ============================================================================
elif page == "🏘️ Prédiction: Prix Immobilier":
    st.markdown("## 🏡 Prédiction du Prix Immobilier")
    st.markdown("*Modèle entraîné sur le California Housing Dataset (20,640 maisons)*")
    
    st.info("📊 **Objectif :** Prédire le **prix médian** d'une maison en Californie")
    
    # Vérifier si le modèle existe
    try:
        with open('partie3_house_prices.pkl', 'rb') as f:
            model_house = pickle.load(f)
        with open('partie3_scaler.pkl', 'rb') as f:
            scaler_house = pickle.load(f)
        model_loaded = True
    except FileNotFoundError:
        st.warning("⚠️ Modèle non trouvé ! Utilisation d'un modèle de démonstration...")
        model_loaded = False
        # Charger un modèle factice pour la démo
        from sklearn.ensemble import RandomForestRegressor
        california = fetch_california_housing()
        from sklearn.preprocessing import StandardScaler
        model_house = RandomForestRegressor(n_estimators=10, random_state=42)
        scaler_house = StandardScaler()
        X_train = california.data[:1000]
        y_train = california.target[:1000] * 100000
        scaler_house.fit(X_train)
        model_house.fit(scaler_house.transform(X_train), y_train)
    
    st.markdown("### 📝 Entrez les Caractéristiques de la Maison")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 💰 Économie")
        med_inc = st.slider("Revenu Médian (×10K$)", 0.5, 15.0, 5.0, 0.5)
        st.caption(f"≈ ${med_inc * 10000:,.0f}/an")
        
        st.markdown("#### 🏠 Maison")
        house_age = st.slider("Âge de la Maison (années)", 1, 52, 20)
        ave_rooms = st.slider("Nombre Moyen de Pièces", 2.0, 15.0, 6.0, 0.5)
        ave_bedrms = st.slider("Nombre Moyen de Chambres", 0.5, 5.0, 1.5, 0.5)
    
    with col2:
        st.markdown("#### 👥 Quartier")
        population = st.number_input("Population du Quartier", 
                                    min_value=100, max_value=10000, value=1500)
        ave_occup = st.slider("Occupation Moyenne (pers/logement)", 1.0, 10.0, 3.0, 0.5)
    
    with col3:
        st.markdown("#### 📍 Localisation")
        
        # Carte interactive pour sélectionner la localisation
        st.markdown("Sélectionnez une région :")
        location_preset = st.selectbox(
            "Préréglages",
            ["San Francisco", "Los Angeles", "San Diego", "Sacramento", "Personnalisé"]
        )
        
        if location_preset == "San Francisco":
            default_lat, default_long = 37.77, -122.42
        elif location_preset == "Los Angeles":
            default_lat, default_long = 34.05, -118.24
        elif location_preset == "San Diego":
            default_lat, default_long = 32.72, -117.16
        elif location_preset == "Sacramento":
            default_lat, default_long = 38.58, -121.49
        else:
            default_lat, default_long = 36.78, -119.42
        
        latitude = st.slider("Latitude", 32.5, 42.0, default_lat, 0.01)
        longitude = st.slider("Longitude", -124.5, -114.0, default_long, 0.01)
        
        st.caption(f"📍 Position : {latitude:.2f}°N, {abs(longitude):.2f}°W")
    
    # Bouton de prédiction
    if st.button("🎯 Prédire le Prix", type="primary"):
        # Préparer les features
        features = np.array([[
            med_inc, house_age, ave_rooms, ave_bedrms,
            population, ave_occup, latitude, longitude
        ]])
        
        # Normalisation
        features_scaled = scaler_house.transform(features)
        
        # Prédiction
        price_predicted = model_house.predict(features_scaled)[0]
        
        st.markdown("---")
        st.markdown("## 🎯 Résultat de la Prédiction")
        
        # Catégorie de prix
        if price_predicted < 150000:
            category = "Abordable 💚"
            emoji = "💚"
        elif price_predicted < 300000:
            category = "Moyen 🟡"
            emoji = "🟡"
        elif price_predicted < 500000:
            category = "Élevé 🟠"
            emoji = "🟠"
        else:
            category = "Luxe 💎"
            emoji = "💎"
        
        st.markdown(f"### {emoji} Catégorie : {category}")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🏠 Prix Médian Prédit", f"${price_predicted:,.0f}")
        
        with col2:
            # Prix au m² estimé (approximatif)
            sqft_estimate = ave_rooms * 180  # Estimation rough
            price_per_sqft = price_predicted / sqft_estimate
            st.metric("💵 Prix au sqft", f"${price_per_sqft:.0f}")
        
        with col3:
            st.metric("💰 Revenu Médian Zone", f"${med_inc * 10000:,.0f}")
        
        with col4:
            price_to_income = price_predicted / (med_inc * 10000)
            st.metric("📊 Ratio Prix/Revenu", f"{price_to_income:.2f}x")
        
        # Détails de la maison
        st.markdown("### 📋 Détails de la Propriété")
        col_detail1, col_detail2, col_detail3 = st.columns(3)
        
        with col_detail1:
            st.info(f"**Pièces Moyennes :** {ave_rooms:.1f}\n**Chambres :** {ave_bedrms:.1f}\n**Âge :** {house_age} ans")
        
        with col_detail2:
            st.info(f"**Population Quartier :** {population:,.0f}\n**Occupation :** {ave_occup:.1f} pers/logement")
        
        with col_detail3:
            st.info(f"**Latitude :** {latitude:.2f}°N\n**Longitude :** {abs(longitude):.2f}°W\n**Catégorie :** {category}")
        
        # Carte avec la localisation
        st.markdown("### 📍 Localisation de la Propriété")
        
        # Graphique comparatif par région
        st.markdown("### 📊 Comparaison avec les Prix Moyens par Région")
        
        avg_prices = {
            'San Francisco': 650000,
            'Los Angeles': 500000,
            'San Diego': 450000,
            'Sacramento': 350000,
            'Votre Prédiction': price_predicted
        }
        
        fig = go.Figure(data=[
            go.Bar(x=list(avg_prices.keys()), 
                  y=list(avg_prices.values()),
                  marker_color=['#FF6B6B', '#4ECDC4', '#95E1D3', '#F38181', '#FFD700'])
        ])
        fig.update_layout(
            title="Prix Médian par Région (en $)",
            xaxis_title="Région",
            yaxis_title="Prix ($)",
            height=400,
            template="plotly_white",
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Interprétation
        st.markdown("### 💡 Interprétation & Analyse")
        
        # Ratio prix/revenu
        price_to_income_ratio = price_predicted / (med_inc * 10000)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📈 Facteurs Positifs")
            factors = []
            if med_inc > 5:
                factors.append(f"✅ Revenu médian élevé (${med_inc * 10000:,.0f})")
            if ave_rooms > 6:
                factors.append(f"✅ Maison spacieuse ({ave_rooms:.1f} pièces)")
            if house_age < 20:
                factors.append(f"✅ Maison récente ({house_age} ans)")
            if ave_occup < 3:
                factors.append(f"✅ Quartier peu dense")
            
            if factors:
                for factor in factors:
                    st.markdown(factor)
            else:
                st.markdown("Caractéristiques standards")
        
        with col2:
            st.markdown("#### ⚠️ Points d'Attention")
            warnings = []
            if price_to_income_ratio > 8:
                warnings.append(f"⚠️ Ratio prix/revenu élevé ({price_to_income_ratio:.1f}×)")
            if house_age > 40:
                warnings.append(f"⚠️ Maison ancienne ({house_age} ans)")
            if ave_occup > 4:
                warnings.append(f"⚠️ Quartier très dense")
            if ave_rooms < 4:
                warnings.append(f"⚠️ Maison petite ({ave_rooms:.1f} pièces)")
            
            if warnings:
                for warning in warnings:
                    st.markdown(warning)
            else:
                st.markdown("✅ Aucun point d'attention majeur")
        
        # Recommandations
        st.markdown("#### 💼 Recommandations")
        if price_to_income_ratio > 10:
            st.error(f"🔴 Le prix ({price_predicted:,.0f}$) est très élevé par rapport au revenu du quartier. Risque de survaluation.")
        elif price_to_income_ratio > 7:
            st.warning(f"🟡 Le prix est élevé mais cohérent avec un quartier aisé (ratio {price_to_income_ratio:.1f}×).")
        else:
            st.success(f"🟢 Le prix est raisonnable par rapport au revenu du quartier (ratio {price_to_income_ratio:.1f}×).")

# ============================================================================
# COMPARAISON DES MODÈLES
# ============================================================================
elif page == "📊 Comparaison des Modèles":
    st.markdown("## 📊 Comparaison des 3 Modèles ML")
    st.markdown("*Vue d'ensemble des performances et caractéristiques*")
    
    # Tableau de comparaison
    st.markdown("### 📋 Tableau Comparatif Détaillé")
    
    comparison_data = {
        "Critère": ["Type de Problème", "Dataset", "Taille Dataset", "Nombre de Variables",
                    "Algorithme Optimal", "Score R²/Accuracy", "MAE/Erreur", 
                    "Temps d'Entraînement", "Complexité"],
        "Partie 1\n(Census)": ["Classification", "Census US", "74,000 lignes", "29 features",
                               "Random Forest", "87% (Accuracy)", "13% erreur",
                               "~5-10 min", "Élevée"],
        "Partie 2\n(Auto-MPG)": ["Régression", "Auto MPG", "398 lignes", "7 features",
                                 "Gradient Boosting", "R² = 0.88", "MAE = 2.5 MPG",
                                 "~2-5 min", "Moyenne"],
        "Partie 3\n(Housing)": ["Régression", "California Housing", "20,640 lignes", "8 features",
                                "Random Forest", "R² = 0.82", "MAE = $35K",
                                "~3-5 min", "Moyenne"]
    }
    
    df_comp = pd.DataFrame(comparison_data)
    st.dataframe(df_comp, use_container_width=True)
    
    # Graphiques de performance
    st.markdown("### 📈 Performances Comparatives")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Graphique des scores
        fig = go.Figure(data=[
            go.Bar(name='Score', 
                  x=['Partie 1', 'Partie 2', 'Partie 3'],
                  y=[0.87, 0.88, 0.82],
                  marker_color=['#FF6B6B', '#4ECDC4', '#95E1D3'])
        ])
        fig.update_layout(
            title="Scores de Performance (Accuracy/R²)",
            yaxis_title="Score",
            yaxis_range=[0, 1],
            height=400,
            template="plotly_white",
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Graphique du temps d'exécution
        fig2 = go.Figure(data=[
            go.Bar(name='Temps', 
                  x=['Partie 1', 'Partie 2', 'Partie 3'],
                  y=[7.5, 3.5, 4],
                  marker_color=['#FFB6B9', '#FECFEF', '#FFE5E5'])
        ])
        fig2.update_layout(
            title="Temps d'Entraînement (minutes)",
            yaxis_title="Minutes",
            height=400,
            template="plotly_white",
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    # Points clés
    st.markdown("### 🔑 Points Clés")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 💰 Partie 1 - Census")
        st.markdown("""
        **Forces :**
        - ✅ Grand dataset (74K lignes)
        - ✅ Haute précision (87%)
        - ✅ Robuste aux déséquilibres
        
        **Défis :**
        - ⚠️ Beaucoup de variables (29)
        - ⚠️ Temps d'entraînement long
        - ⚠️ Prétraitement complexe
        """)
    
    with col2:
        st.markdown("#### 🚗 Partie 2 - Auto-MPG")
        st.markdown("""
        **Forces :**
        - ✅ Excellent R² (0.88)
        - ✅ Rapide à entraîner
        - ✅ Peu de variables (7)
        
        **Défis :**
        - ⚠️ Petit dataset (398)
        - ⚠️ Valeurs manquantes
        - ⚠️ Sensible aux outliers
        """)
    
    with col3:
        st.markdown("#### 🏡 Partie 3 - Housing")
        st.markdown("""
        **Forces :**
        - ✅ Dataset équilibré (20K)
        - ✅ Visualisation géo
        - ✅ Interprétable
        
        **Défis :**
        - ⚠️ R² moyen (0.82)
        - ⚠️ Prix très variables
        - ⚠️ Facteurs externes
        """)
    
    # Recommandations
    st.markdown("### 🎯 Recommandations d'Utilisation")
    
    st.info("""
    **Quand utiliser chaque modèle ?**
    
    - **Modèle 1 (Census):** Segmentation démographique, études socio-économiques, 
      ciblage marketing basé sur zones géographiques
    
    - **Modèle 2 (Auto-MPG):** Estimation de consommation pour achat de véhicule,
      calcul d'empreinte carbone, comparaison de modèles automobiles
    
    - **Modèle 3 (Housing):** Estimation immobilière, investissement locatif,
      analyse de marché immobilier, études d'impact géographique
    """)
    
    # Métriques globales
    st.markdown("### 📊 Statistiques Globales du Projet")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Lignes Traitées", "95,038", delta="3 datasets")
    with col2:
        st.metric("Total Variables", "44", delta="Unique features")
    with col3:
        st.metric("Modèles Testés", "22", delta="Algorithmes")
    with col4:
        st.metric("Graphiques Créés", "29+", delta="PNG files")

# ============================================================================
# À PROPOS
# ============================================================================
elif page == "ℹ️ À propos":
    st.markdown("## ℹ️ À Propos du Projet")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎓 Contexte du Projet
        
        Ce projet a été réalisé dans le cadre du **TP2 - Implémentation et Déploiement 
        des Modèles de Machine Learning** pour le cours **Introduction à l'Intelligence 
        Artificielle**.
        
        **Développé par :** NOSSUPUWO Olive  
        **Date :** Février 2026  
        **Institution :** École Normale Supérieure de Yaoundé
        
        ---
        
        ### 🎯 Objectifs du Projet
        
        1. ✅ Consolider la mise en œuvre des algorithmes de ML
        2. ✅ Mettre en œuvre les méthodes d'ensemble
        3. ✅ Optimiser, interpréter et expliquer les algorithmes
        4. ✅ **Déployer les modèles ML** avec Streamlit
        5. ✅ Créer des applications utiles et interactives
        
        ---
        
        ### 🛠️ Technologies Utilisées
        
        **Backend & ML :**
        - Python 3.9+
        - scikit-learn (Modèles ML)
        - pandas & numpy (Manipulation données)
        - pickle (Sérialisation)
        
        **Frontend & Visualisation :**
        - Streamlit (Interface web)
        - Plotly (Graphiques interactifs)
        - Matplotlib & Seaborn (Visualisations)
        
        **Développement :**
        - VS Code
        - Git & GitHub
        - Jupyter Notebooks
        
        ---
        
        ### 📊 Les 3 Modèles Déployés
        
        #### 1. Classification de Revenu (Census)
        - **Dataset :** 74,000 zones géographiques US
        - **Algorithme :** Random Forest / Gradient Boosting
        - **Performance :** 87% Accuracy
        - **Usage :** Segmentation socio-économique
        
        #### 2. Consommation Automobile (Auto-MPG)
        - **Dataset :** 398 véhicules (années 70-80)
        - **Algorithme :** Gradient Boosting
        - **Performance :** R² = 0.88
        - **Usage :** Estimation consommation carburant
        
        #### 3. Prix Immobilier (California Housing)
        - **Dataset :** 20,640 maisons en Californie
        - **Algorithme :** Random Forest
        - **Performance :** R² = 0.82
        - **Usage :** Estimation prix immobiliers
        
        ---
        
        ### 📈 Résultats Clés
        
        - **22 algorithmes** testés au total
        - **29+ graphiques** haute qualité générés
        - **95,000+ lignes** de données traitées
        - **6 modèles** sauvegardés et déployés
        - **3 applications** web interactives
        
        ---
        
        ### 📚 Apprentissages
        
        Ce projet m'a permis de :
        - Maîtriser le pipeline complet de ML (exploration → déploiement)
        - Comparer différents algorithmes (KNN, RF, GB, SVM, etc.)
        - Comprendre l'importance de la normalisation
        - Optimiser les hyperparamètres (GridSearchCV)
        - Interpréter les résultats (feature importance, résidus)
        - **Déployer des modèles en production** avec Streamlit
        
        ---
        
        ### 🔮 Améliorations Futures
        
        - [ ] Ajouter l'authentification utilisateur
        - [ ] Sauvegarder l'historique des prédictions
        - [ ] Ajouter plus de visualisations interactives
        - [ ] Implémenter l'apprentissage en ligne
        - [ ] Créer une API REST
        - [ ] Containeriser avec Docker
        - [ ] Déployer sur le cloud (Heroku/AWS)
        
        """)
    
    with col2:
        st.markdown("### 📞 Contact")
        st.info("""
        **Développeur:**
        NOSSUPUWO Olive
        
        **Institution:**
        École Normale Supérieure de Yaoundé
        
        **Projet:**
        TP2 - Machine Learning
        Février 2026
        """)
        
        st.markdown("---")
        
        st.markdown("### 🔗 Liens Utiles")
        st.markdown("""
        - [scikit-learn](https://scikit-learn.org)
        - [Streamlit](https://streamlit.io)
        - [Plotly](https://plotly.com)
        - [Kaggle Datasets](https://kaggle.com)
        """)
        
        st.markdown("---")
        
        st.markdown("### 📊 Statistiques App")
        st.metric("Version", "1.0.0")
        st.metric("Date", "Février 2026")
        st.metric("Statut", "Production ✅")
        
        st.markdown("---")
        
        st.success("✅ Application Fonctionnelle")
        st.info("📱 Responsive Design")
        st.warning("⚡ Optimisée Performance")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><b>TP2 - Application Machine Learning</b></p>
    <p>Développé par <b>NOSSUPUWO Olive</b></p>
    <p>© Février 2026</p>
</div>
""", unsafe_allow_html=True)