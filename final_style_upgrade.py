#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Lire le fichier
with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Nouveau CSS premium
new_css = '''# Style CSS personnalisé - Thème Premium Sophistiqué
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
""", unsafe_allow_html=True)'''

# Trouver et remplacer le bloc CSS
start_marker = '# Style CSS personnalisé - Thème Clair AMÉLIORÉ'
end_marker = '""", unsafe_allow_html=True)'

start_idx = content.find(start_marker)
if start_idx != -1:
    # Trouver le deuxième occurrence de end_marker après start_idx
    search_start = start_idx
    end_idx = content.find(end_marker, search_start)
    
    if end_idx != -1:
        end_idx += len(end_marker)
        
        # Remplacer
        new_content = content[:start_idx] + new_css + '\n\n' + content[end_idx:]
        
        with open('app_streamlit.py', 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        print('✨ Style premium sophistiqué appliqué avec succès!')
    else:
        print('❌ Fin du bloc CSS non trouvée!')
else:
    print('❌ Début du bloc CSS non trouvé!')
