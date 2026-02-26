#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Remplacer use_column_width=True par use_container_width=True
content = content.replace('use_column_width=True', 'use_container_width=True')

# 2. Remplacer les couleurs pour le thème sombre
# Fond de l'app - noir/gris très foncé
content = content.replace('background-color: #FFFFFF', 'background-color: #1A1A1A')

# Texte - blanc
content = content.replace('color: #1E1E1E', 'color: #FFFFFF')
content = content.replace('color: #555555', 'color: #CCCCCC')

# Sidebar - gris foncé
content = content.replace('background-color: #F0F2F6', 'background-color: #2D2D2D')

# Titres - teintes claires
content = content.replace('color: #2C3E50', 'color: #E8E8E8')

# Tables - couleurs adaptées
content = content.replace('background-color: #F5F5F5', 'background-color: #252525')

# Conteneurs info/success/warning/error avec fonds sombres
content = content.replace('background-color: #E3F2FD', 'background-color: #1E3A5F')  # Info bleu sombre
content = content.replace('background-color: #E8F5E9', 'background-color: #1B3A1B')  # Success vert sombre
content = content.replace('background-color: #FFF3E0', 'background-color: #3D2817')  # Warning orange sombre
content = content.replace('background-color: #FFEBEE', 'background-color: #3D1B1B')  # Error rouge sombre

# Textes dans les conteneurs
content = content.replace('color: #0D47A1', 'color: #5DADE2')  # Info texte
content = content.replace('color: #1B5E20', 'color: #66BB6A')  # Success texte
content = content.replace('color: #E65100', 'color: #FFB74D')  # Warning texte
content = content.replace('color: #B71C1C', 'color: #EF5350')  # Error texte

with open('app_streamlit.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('✅ Thème sombre appliqué et use_column_width remplacé!')
