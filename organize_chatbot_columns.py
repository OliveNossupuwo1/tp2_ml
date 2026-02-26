#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Organiser le chatbot à droite pour toutes les pages avec des colonnes
"""

import re

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Pages à traiter (autres que celle déjà modifiée - Accueil)
pages_to_update = [
    "📊 Partie 1: Résultats & Questions",
    "🚗 Partie 2: Résultats & Questions",
    "🏡 Partie 3: Résultats & Questions",
    "💰 Prédiction: Classification Revenu",
    "🚙 Prédiction: Consommation Voiture",
    "🏘️ Prédiction: Prix Immobilier",
    "📊 Comparaison des Modèles",
    "ℹ️ À propos"
]

# Pattern pour trouver le début de chaque page
for page_name in pages_to_update:
    # Créer un pattern qui trouvera le début de la page
    page_pattern = f'elif page == "{page_name}":'
    
    if page_pattern in content:
        print(f"Trouvé: {page_name}")
        
        # Trouver la position
        pos = content.find(page_pattern)
        
        # Insérer le code de colonnes juste après la condition de la page
        # Trouver la première ligne de contenu réel après elif
        line_end = content.find('\n', pos)
        next_line_start = line_end + 1
        
        # Insérer une ligne vide et le code de colonne
        insert_code = '    main_col, chat_col = st.columns([3, 1], gap="large")\n    with main_col:\n'
        
        content = content[:next_line_start] + insert_code + content[next_line_start:]
        
        print(f"✅ Colonne ajoutée pour: {page_name}")
    else:
        print(f"⚠️ Pas trouvé: {page_name}")

# Maintenant, trouver la fin de chaque page et ajouter le chatbot
# C'est plus complexe - il faut trouver où chaque page se termine

# Pattern pour trouver le début de chaque page avec 'elif'
elif_pattern = r'elif page == "[^"]*":'
matches = list(re.finditer(elif_pattern, content))

print(f"\nTotal de pages trouvées: {len(matches)}")

# Pour chaque page (sauf la première qui est Accueil), ajouter le chatbot
# On va chercher les positions des transitions entre pages
for i, match in enumerate(matches[1:], start=1):  # Commencer à partir de la deuxième page (Partie 1)
    # La position de la page actuelle
    current_pos = match.start()
    
    # La position de la prochaine page (ou de la fin du fichier)
    if i < len(matches) - 1:
        next_pos = matches[i].start()
    else:
        next_pos = len(content)
    
    # On cherche la dernière ligne substantielle avant la prochaine page
    # C'est une heuristique - on cherche un pattern qui indique la fin du contenu
    
    # Obtenir le contenu de cette page
    page_content = content[current_pos:next_pos]
    
    # Chercher la dernière ligne non-vide avant le elif suivant
    lines = page_content.split('\n')
    
    # On va insérer le chatbot à la fin de la page
    # Chercher la dernière ligne avec du contenu significatif
    last_content_line = -1
    for j in range(len(lines) - 1, -1, -1):
        line = lines[j].strip()
        if line and not line.startswith('elif page =='):
            last_content_line = j
            break
    
    if last_content_line >= 0:
        # Ajouter l'indentation appropriée et le chatbot
        indent = "    "
        chatbot_code = f"\n{indent}with chat_col:\n{indent}    display_right_chatbot()"
        
        # Insérer après la dernière ligne de contenu
        insert_at = current_pos + sum(len(lines[k]) + 1 for k in range(last_content_line + 1))
        
        # Mais c'est complexe avec les indentations
        # Je vais plutôt faire une approche plus simple

# Approche alternative: remplacer le pattern avant chaque elif
# Ce qui suit doit être: fermeture du "with main_col:", puis ouverture du "with chat_col:"

# Faire une première passe pour identifier les fins de pages
# Chercher tous les endroits où on passe d'une page à l'autre
# et ajouter le chatbot

content_updated = False

# Pour simplifier, on va ajouter le chatbot juste avant chaque "elif" suivant (sauf le premier)
elif_positions = [(m.start(), m.group()) for m in re.finditer(r'elif page ==', content)]

print(f"Positions des elif: {len(elif_positions)}")

# Pour chaque elif (sauf le dernier), ajouter le chatbot avant
for i in range(1, len(elif_positions) - 1):
    pos = elif_positions[i][0]
    
    # Trouver la fin de la ligne précédente
    prev_newline = content.rfind('\n', 0, pos)
    
    # Insérer le code du chatbot
    chatbot_insert = '\n    with chat_col:\n        display_right_chatbot()\n'
    
    content = content[:prev_newline] + chatbot_insert + content[prev_newline:]
    content_updated = True

if content_updated:
    # Sauvegarder
    with open('app_streamlit.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('\n✅ Chatbot à droite pour toutes les pages!')
else:
    print('\n⚠️ Aucune modification nécessaire')
