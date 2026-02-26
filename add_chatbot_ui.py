#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ajouter l'interface du chatbot à la sidebar
"""

with open('app_streamlit.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Code de l'interface chatbot à insérer
chatbot_ui = '''
# ============================================================================
# INTERFACE CHATBOT DANS LA SIDEBAR
# ============================================================================

st.sidebar.markdown("---")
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
                st.markdown(f"**Assistant:** {msg['content']}")

'''

# Trouver la position juste avant "# PAGE ACCUEIL"
insert_marker = '# ============================================================================\n# PAGE ACCUEIL\n# ============================================================================\n'
insert_position = content.find(insert_marker)

if insert_position != -1:
    # Insérer le code
    new_content = content[:insert_position] + chatbot_ui + '\n' + content[insert_position:]
    
    with open('app_streamlit.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print('✅ Interface chatbot ajoutée à la sidebar!')
else:
    print('❌ Position d\'insertion non trouvée!')
