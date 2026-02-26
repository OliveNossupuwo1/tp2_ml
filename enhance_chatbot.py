#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Améliorations du système de chatbot avec réponses contextuelles
"""

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Trouver la classe MLChatBot
start_idx = None
end_idx = None

for i, line in enumerate(lines):
    if 'class MLChatBot:' in line:
        start_idx = i
    if start_idx is not None and i > start_idx and 'if \'chatbot\' not in st.session_state:' in line:
        end_idx = i
        break

if start_idx and end_idx:
    # Nouvelle classe améliorée
    new_class = '''class MLChatBot:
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

'''
    
    # Remplacer l'ancienne classe
    new_lines = lines[:start_idx] + [new_class + '\n'] + lines[end_idx:]
    
    with open('app_streamlit.py', 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    
    print('✅ Chatbot amélioré avec réponses contextuelles!')
else:
    print('❌ Classe MLChatBot non trouvée!')
