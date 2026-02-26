#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Remplacer les lignes avec les mauvais emojis
content = re.sub(r'elif page == "[^"]*Prédiction: Consommation Voiture', 'elif page == "🚙 Prédiction: Consommation Voiture', content)
content = re.sub(r'elif page == "[^"]*Prédiction: Prix Immobilier', 'elif page == "🏘️ Prédiction: Prix Immobilier', content)

with open('app_streamlit.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Fixed!')
