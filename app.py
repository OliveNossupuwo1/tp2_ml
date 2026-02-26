"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    APPLICATION WEB - TP2 ML                                  ║
║              Déploiement des 3 Modèles de Machine Learning                   ║
║                                                                              ║
║  Auteur: NOSSUPUWO Olive                                                     ║
║  Date: Février 2026                                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import pickle
import os
import glob

app = Flask(__name__)

# Dossier racine du projet pour les images
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Configuration CORS pour permettre les requêtes locales
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
    response.headers.add('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
    return response

# ============================================================================
# CHARGEMENT DES MODÈLES
# ============================================================================

MODELS = {}
SCALERS = {}

def load_models():
    """Charge tous les modèles ML"""
    global MODELS, SCALERS

    print("Chargement des modèles...")

    # Modèle Census (Classification Revenu)
    try:
        with open('census.pkl', 'rb') as f:
            MODELS['census'] = pickle.load(f)
        with open('scaler_census.pkl', 'rb') as f:
            SCALERS['census'] = pickle.load(f)
        print("[OK] Modèle Census chargé")
    except Exception as e:
        print(f"[ERR] Modèle Census non trouvé: {e}")
        MODELS['census'] = None
        SCALERS['census'] = None

    # Modèle Auto-MPG (Consommation)
    try:
        with open('auto-mpg.pkl', 'rb') as f:
            MODELS['auto_mpg'] = pickle.load(f)
        with open('scaler_auto_mpg.pkl', 'rb') as f:
            SCALERS['auto_mpg'] = pickle.load(f)
        print("[OK] Modèle Auto-MPG chargé")
    except Exception as e:
        print(f"[ERR] Modèle Auto-MPG non trouvé: {e}")
        MODELS['auto_mpg'] = None
        SCALERS['auto_mpg'] = None

    # Modèle Housing (Prix Immobilier)
    try:
        with open('partie3_house_prices.pkl', 'rb') as f:
            MODELS['housing'] = pickle.load(f)
        with open('partie3_scaler.pkl', 'rb') as f:
            SCALERS['housing'] = pickle.load(f)
        print("[OK] Modèle Housing chargé")
    except Exception as e:
        print(f"[ERR] Modèle Housing non trouvé, création d'un modèle démo: {e}")
        # Créer un modèle de démonstration
        try:
            from sklearn.datasets import fetch_california_housing
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.preprocessing import StandardScaler

            california = fetch_california_housing()
            MODELS['housing'] = RandomForestRegressor(n_estimators=10, random_state=42)
            SCALERS['housing'] = StandardScaler()
            X_train = california.data[:1000]
            y_train = california.target[:1000] * 100000
            SCALERS['housing'].fit(X_train)
            MODELS['housing'].fit(SCALERS['housing'].transform(X_train), y_train)
            print("[OK] Modèle Housing démo créé")
        except Exception as e2:
            print(f"[ERR] Impossible de créer le modèle démo: {e2}")
            MODELS['housing'] = None
            SCALERS['housing'] = None

# Charger les modèles au démarrage
load_models()

# ============================================================================
# CHATBOT INTELLIGENT
# ============================================================================

class MLChatBot:
    """Chatbot intelligent pour assister les utilisateurs"""

    def __init__(self):
        self.responses = {
            "modèles": "Nous avons 3 modèles ML : Classification Revenu (87% accuracy), Consommation Auto (R²=0.88), et Prix Immobilier (R²=0.82).",
            "utiliser": "Sélectionnez un modèle dans le menu, entrez les paramètres, puis cliquez sur Prédire pour obtenir le résultat.",
            "revenu": "Le modèle de classification prédit si le revenu d'une zone est supérieur ou inférieur à 50K$ basé sur 29 variables démographiques.",
            "consommation": "Le modèle Auto-MPG prédit la consommation en Miles Per Gallon basé sur le poids, la puissance, les cylindres, etc.",
            "immobilier": "Le modèle Housing prédit le prix médian des maisons en Californie basé sur le revenu, la localisation et la taille.",
            "précision": "Classification: 87% accuracy, Auto-MPG: R²=0.88, Housing: R²=0.82. Tous sont de bons scores pour des applications réelles.",
            "aide": "Je peux vous aider avec : les modèles disponibles, comment les utiliser, interpréter les résultats, et comprendre les facteurs importants.",
            "bonjour": "Bonjour ! Je suis votre assistant IA pour les prédictions ML. Comment puis-je vous aider ?",
            "merci": "De rien ! N'hésitez pas si vous avez d'autres questions."
        }

    def get_response(self, message):
        message_lower = message.lower()

        for key, response in self.responses.items():
            if key in message_lower:
                return response

        return "Je ne comprends pas cette question. Essayez de demander : 'Quels modèles ?', 'Comment utiliser ?', ou 'Quelle précision ?'"

chatbot = MLChatBot()

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Page principale"""
    return render_template('index.html')

@app.route('/api/test')
def test():
    """Route de test"""
    return jsonify({'status': 'ok', 'message': 'Serveur Flask opérationnel'})

@app.route('/api/predict/census', methods=['POST'])
def predict_census():
    """Prédiction Classification Revenu"""
    try:
        data = request.json

        if MODELS.get('census') is None or SCALERS.get('census') is None:
            return jsonify({'error': 'Modèle non chargé. Exécutez partie1_classification.py d\'abord.'}), 400

        features = np.array([[
            float(data['total_pop']), float(data['men']), float(data['women']), float(data['hispanic']),
            float(data['white']), float(data['black']), float(data['native']), float(data['asian']), float(data['pacific']),
            float(data['income_per_cap']), float(data['poverty']), float(data['child_poverty']),
            float(data['professional']), float(data['service']), float(data['office']), float(data['construction']),
            float(data['production']), float(data['drive']), float(data['carpool']), float(data['transit']),
            float(data['walk']), float(data['work_at_home']), float(data['mean_commute']), float(data['employed']),
            float(data['private_work']), float(data['public_work']), float(data['self_employed']),
            float(data['family_work']), float(data['unemployment'])
        ]])

        features_scaled = SCALERS['census'].transform(features)
        prediction = MODELS['census'].predict(features_scaled)[0]
        proba = MODELS['census'].predict_proba(features_scaled)[0]

        return jsonify({
            'prediction': int(prediction),
            'class_label': '> 50K$' if prediction == 1 else '≤ 50K$',
            'probability_low': float(proba[0]),
            'probability_high': float(proba[1]),
            'confidence': float(max(proba)) * 100
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/auto_mpg', methods=['POST'])
def predict_auto_mpg():
    """Prédiction Consommation Voiture"""
    try:
        data = request.json

        if MODELS.get('auto_mpg') is None or SCALERS.get('auto_mpg') is None:
            return jsonify({'error': 'Modèle non chargé. Exécutez partie2_regression.py d\'abord.'}), 400

        features = np.array([[
            float(data['cylinders']), float(data['displacement']), float(data['horsepower']),
            float(data['weight']), float(data['acceleration']), float(data['model_year']), float(data['origin'])
        ]])

        features_scaled = SCALERS['auto_mpg'].transform(features)
        mpg_predicted = MODELS['auto_mpg'].predict(features_scaled)[0]
        l_100km = 235.214 / mpg_predicted

        # Catégorisation
        if mpg_predicted >= 30:
            category = "Économique"
            category_color = "success"
        elif mpg_predicted >= 20:
            category = "Moyenne"
            category_color = "warning"
        else:
            category = "Gourmande"
            category_color = "danger"

        return jsonify({
            'mpg': float(mpg_predicted),
            'l_100km': float(l_100km),
            'category': category,
            'category_color': category_color
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/housing', methods=['POST'])
def predict_housing():
    """Prédiction Prix Immobilier"""
    try:
        data = request.json

        if MODELS.get('housing') is None or SCALERS.get('housing') is None:
            return jsonify({'error': 'Modèle Housing non disponible'}), 400

        # Utiliser un DataFrame pour correspondre aux feature names du scaler
        features = pd.DataFrame([[
            float(data['med_inc']), float(data['house_age']), float(data['ave_rooms']), float(data['ave_bedrms']),
            float(data['population']), float(data['ave_occup']), float(data['latitude']), float(data['longitude'])
        ]], columns=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude'])

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            features_scaled = SCALERS['housing'].transform(features)
        price_predicted = MODELS['housing'].predict(features_scaled)[0]

        # Catégorisation
        if price_predicted < 150000:
            category = "Abordable"
            category_color = "success"
        elif price_predicted < 300000:
            category = "Moyen"
            category_color = "info"
        elif price_predicted < 500000:
            category = "Élevé"
            category_color = "warning"
        else:
            category = "Luxe"
            category_color = "danger"

        price_to_income = price_predicted / (data['med_inc'] * 10000)

        return jsonify({
            'price': float(price_predicted),
            'category': category,
            'category_color': category_color,
            'price_to_income_ratio': float(price_to_income)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat():
    """Endpoint du chatbot"""
    try:
        data = request.json
        message = data.get('message', '')
        response = chatbot.get_response(message)
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models/status')
def models_status():
    """Vérifie le statut des modèles"""
    return jsonify({
        'census': MODELS.get('census') is not None,
        'auto_mpg': MODELS.get('auto_mpg') is not None,
        'housing': MODELS.get('housing') is not None
    })

# ============================================================================
# ROUTES POUR LES IMAGES
# ============================================================================

@app.route('/images/<filename>')
def serve_image(filename):
    """Sert les images PNG du projet"""
    return send_from_directory(PROJECT_ROOT, filename)

@app.route('/api/images/<partie>')
def get_images(partie):
    """Retourne la liste des images pour une partie donnée"""
    try:
        all_images = glob.glob(os.path.join(PROJECT_ROOT, '*.png'))

        # Filtrer selon la partie
        if partie == 'partie1':
            # Images numérotées 01-17 qui ne sont pas partie3
            images = [os.path.basename(f) for f in all_images
                     if os.path.basename(f)[0:2].isdigit()
                     and not os.path.basename(f).startswith('partie3')
                     and not os.path.basename(f).startswith('01_auto')
                     and not os.path.basename(f).startswith('02_correlation')
                     and not os.path.basename(f).startswith('03_knn')
                     and not os.path.basename(f).startswith('04_normalization')
                     and not os.path.basename(f).startswith('05_knn')
                     and not os.path.basename(f).startswith('06_models')
                     and not os.path.basename(f).startswith('07_predictions')]
            # Réessayer avec un filtre plus simple pour partie 1
            images = []
            for f in all_images:
                name = os.path.basename(f)
                if name.startswith(('01_analyse', '02_pairplot', '03_correlation', '04_confusion',
                                   '05_knn_k', '06_models', '07_decision', '08_tree', '09_grid',
                                   '10_bagging', '11_random', '12_gradient', '13_ensemble',
                                   '14_feature', '15_roc', '16_auc', '17_final')):
                    images.append(name)
        elif partie == 'partie2':
            images = [os.path.basename(f) for f in all_images
                     if os.path.basename(f).startswith(('01_auto', '02_correlation', '03_knn_k_parameter_no',
                                                        '04_normalization', '05_knn_k_parameter_with',
                                                        '06_models_comparison_all', '07_predictions'))]
        elif partie == 'partie3':
            images = [os.path.basename(f) for f in all_images
                     if os.path.basename(f).startswith('partie3')]
        else:
            images = [os.path.basename(f) for f in all_images]

        # Trier les images
        images.sort()

        return jsonify({'images': images, 'count': len(images)})
    except Exception as e:
        return jsonify({'error': str(e), 'images': []}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
