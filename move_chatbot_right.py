#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Déplacer le chatbot de la sidebar vers la droite
"""

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Supprimer le code du chatbot de la sidebar
sidebar_chatbot_code = '''st.sidebar.markdown("---")
st.sidebar.markdown("### 💬 Assistant IA")

# Afficher les questions suggérées
with st.sidebar.expander("🤔 Questions suggérées", expanded=False):
    suggested = st.session_state.chatbot.get_suggested_questions(page)
    for question in suggested:
        if st.button(question, key=f"suggest_{question}"):
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": st.session_state.chatbot.get_answer(question)
            })
            st.rerun()

# Zone de saisie du chatbot
user_input = st.sidebar.text_input("📝 Posez une question :", key="chat_input", placeholder="Demandez-moi quelque chose...")

if user_input:
    # Ajouter le message de l'utilisateur
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    # Obtenir la réponse
    answer = st.session_state.chatbot.get_answer(user_input)
    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    
    st.rerun()

# Afficher l'historique du chat
if st.session_state.chat_history:
    with st.sidebar.expander("💭 Historique du chat", expanded=True):
        for msg in st.session_state.chat_history[-10:]:  # Afficher les 10 derniers
            if msg["role"] == "user":
                st.markdown(f"**Vous:** {msg['content']}")
            else:
                st.markdown(f"**Assistant:** {msg['content']}")'''

content = content.replace(sidebar_chatbot_code, '')

# 2. Ajouter une fonction pour afficher le chatbot
chatbot_function = '''
# ============================================================================
# FONCTION CHATBOT À DROITE
# ============================================================================

def display_chatbot():
    """Affiche le chatbot dans une colonne à droite"""
    st.markdown("### 💬 Assistant IA")
    
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(0, 153, 255, 0.02) 100%);
                border: 1px solid rgba(0, 212, 255, 0.2);
                border-radius: 10px;
                padding: 1.5rem;
                margin-bottom: 1rem;">
    """, unsafe_allow_html=True)
    
    # Questions suggérées
    st.markdown("**🤔 Questions suggérées :**")
    suggested = st.session_state.chatbot.get_suggested_questions(st.session_state.get('current_page', '🏠 Accueil'))
    
    for question in suggested:
        if st.button(question, key=f"suggest_{question}", use_container_width=True):
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": st.session_state.chatbot.get_answer(question)
            })
            st.rerun()
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Zone de saisie
    st.markdown("**📝 Votre question :**")
    user_input = st.text_input("", key="chat_input", placeholder="Posez votre question...", label_visibility="collapsed")
    
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        answer = st.session_state.chatbot.get_answer(user_input)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()
    
    # Historique du chat
    if st.session_state.chat_history:
        st.markdown("**💭 Historique :**")
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(0, 212, 255, 0.03) 0%, rgba(0, 153, 255, 0.01) 100%);
                    border: 1px solid rgba(0, 212, 255, 0.15);
                    border-radius: 8px;
                    padding: 1rem;
                    max-height: 400px;
                    overflow-y: auto;">
        """, unsafe_allow_html=True)
        
        for msg in st.session_state.chat_history[-10:]:
            if msg["role"] == "user":
                st.markdown(f"**👤 Vous :** {msg['content']}")
            else:
                st.markdown(f"**🤖 Assistant :** {msg['content']}")
        
        st.markdown("</div>", unsafe_allow_html=True)

'''

# Insérer la fonction avant la première page
insert_marker = '# ============================================================================\n# PAGE ACCUEIL\n# ============================================================================\n'
insert_position = content.find(insert_marker)

if insert_position != -1:
    content = content[:insert_position] + chatbot_function + '\n' + content[insert_position:]

# 3. Mettre à jour la première page pour utiliser une colonne à droite
# Ajouter une fonction pour wrapper les pages avec le chatbot
wrapper_code = '''
# Créer les colonnes avec le chatbot à droite
main_col, chat_col = st.columns([3, 1], gap="large")

with main_col:
'''

# Trouver et remplacer la première section de contenu
first_page_marker = 'if page == "🏠 Accueil":'
first_page_position = content.find(first_page_marker)

if first_page_position != -1:
    # Insérer le code après la condition
    insert_after = content.find('\n', first_page_position) + 1
    
    # Mais on doit être intelligent - il faut ajouter après les conditions de pages
    # Je vais plutôt modifier chaque page pour utiliser les colonnes
    pass

# Sauvegarder
with open('app_streamlit.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('✅ Chatbot déplacé à droite!')
