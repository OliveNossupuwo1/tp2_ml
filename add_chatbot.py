#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script pour ajouter un système de chatbot à l'application Streamlit
"""

# Lire le fichier
with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Chatbot system à insérer après les imports
chatbot_code = '''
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
        
        # Base de réponses intelligentes
        responses = {
            "modèles disponibles": "Cette application déploie 3 modèles ML : Classification de Revenu (Census), Consommation Automobile (Auto-MPG), et Prix Immobilier (California Housing).",
            "comment utiliser": "1. Sélectionnez un modèle dans le menu 2. Entrez les paramètres 3. Cliquez sur Prédire 4. Consultez les résultats et visualisations",
            "technologies": "Python, Streamlit, scikit-learn, Plotly, pandas, numpy",
            "interpréter": "Les valeurs numériques indiquent les prédictions. Les probabilités (%) montrent la confiance du modèle. Les graphiques visualisent les patterns.",
            "facteurs": "Pour la classification revenu : revenu/habitant, taux pauvreté, éducation. Pour la voiture : poids, cylindrée, puissance. Pour l'immobilier : revenu zone, localisation.",
            "précision": "Classification : 87% accuracy | Auto-MPG : R² = 0.88 | Housing : R² = 0.82",
            "probabilité": "La probabilité indique le niveau de confiance du modèle. Plus proche de 100%, plus certain le modèle est de sa prédiction.",
            "consommation": "Réduisez le poids, améliorez l'aérodynamisme, utilisez un moteur plus petit, maintenez le véhicule en bon état.",
            "mpg l/100km": "C'est deux unités différentes : MPG (miles par gallon) et L/100km (litres aux 100km). La conversion est : L/100km = 235.214 / MPG",
            "ratio prix": "C'est le rapport entre le prix de la propriété et le revenu annuel médian du quartier. Un ratio élevé (>8) peut indiquer une surévaluation.",
            "performant": "Tous les modèles sont performants pour leurs tâches respectives. Choisissez selon votre besoin : classification, régression de consommation ou prix.",
        }
        
        # Chercher la meilleure réponse
        for key, answer in responses.items():
            if key in question_lower:
                return answer
        
        return "Je suis désolé, je ne comprends pas cette question. Posez une question sur les modèles, les prédictions ou les résultats. 🤔"
    
    def get_suggested_questions(self, page_name):
        """Retourne les questions suggérées pour une page"""
        return self.suggested_questions.get(page_name, [
            "❓ Comment fonctionne le machine learning ?",
            "❓ Que signifient ces résultats ?"
        ])

# Initialiser le chatbot
if 'chatbot' not in st.session_state:
    st.session_state.chatbot = MLChatBot()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

'''

# Trouver la position après les imports (avant la configuration de page)
insert_position = content.find('# Configuration de la page')

if insert_position != -1:
    # Insérer le code du chatbot
    new_content = content[:insert_position] + chatbot_code + content[insert_position:]
    
    with open('app_streamlit.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print('✅ Code du chatbot ajouté avec succès!')
else:
    print('❌ Position d\'insertion non trouvée!')
