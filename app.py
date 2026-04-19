import streamlit as st
from st_copy_to_clipboard import st_copy_to_clipboard
import numpy as np
import random
import matplotlib.pyplot as plt
from ai_social_media_creator_1 import SocialMediaContentCreator, TONE_TEMPERATURE

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Content Creator", page_icon="📱", layout="wide")

# --- STYLE ---
st.markdown("""
    <style>
    .main { background-color: #0f0f1a; color: white; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #00d4ff; color: black; font-weight: bold; }
    .stSelectbox, .stTextInput { color: white; }
    div[data-testid="stExpander"] { border: 1px solid #333355; }
    </style>
    """, unsafe_allow_html=True)

# --- SESSION STATE ---
# We initialize the creator once and store it so it doesn't retrain on every click
if 'creator' not in st.session_state:
    with st.spinner("🚀 Initializing AI Engine & Training Models (this may take a minute)..."):
        st.session_state.creator = SocialMediaContentCreator(embed_dim=32, hidden_dim=128)
    st.success("Engine Ready!")

creator = st.session_state.creator

# --- SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Generation Settings")
    platform = st.selectbox("Target Platform", options=creator.platforms, index=0)
    tone = st.selectbox("Post Tone", options=list(TONE_TEMPERATURE.keys()), index=1)
    n_posts = st.slider("Number of Variants", 1, 5, 2)
    
    st.divider()
    if st.button("📊 View Training Dashboard"):
        st.session_state.show_dashboard = True

# --- MAIN INTERFACE ---
st.title("📱 AI Social Media Content Creator")
st.caption("Powered by Vanilla RNN, LSTM, RAG, and K-Means Clustering")

topic = st.text_input("What is your post about?", placeholder="e.g., launching my new productivity app...")

if st.button("✨ Generate Content"):
    if topic:
        with st.spinner(f"Brainstorming {platform} posts..."):
            posts = creator.generate(topic=topic, platform=platform, tone=tone, n_posts=n_posts)
            
            st.subheader(f"Generated for {platform.capitalize()} ({tone})")
            
            # Create columns for the different post variants
            cols = st.columns(n_posts)
            
            for i, post in enumerate(posts):
                with cols[i % n_posts]:
                    st.markdown(f"**Option {i+1}**")
                    
                    # Option A: Simple Text Area (Easy to highlight/copy)
                    st.text_area("Post Content", value=post, height=150, key=f"text_{i}")
                    
                    # Option B: Real Clipboard Button (Requires: pip install st-copy-to-clipboard)
                    st_copy_to_clipboard(post, key=f"copy_{i}")
    else:
        st.warning("Please enter a topic first!")

# --- DASHBOARD MODAL/SECTION ---
if st.session_state.get('show_dashboard'):
    st.divider()
    st.header("📈 Engine Analytics")
    
    # We can capture the plot from your existing logic
    # or recreate the logic here to show it in Streamlit
    fig = plt.figure(figsize=(12, 8), facecolor="#0f0f1a")
    # (Note: For best results, refactor your plot_training_dashboard 
    # to return the figure object, then call st.pyplot(fig))
    
    st.write("Current Vocabulary Size:", len(creator.vocab))
    
    tab1, tab2 = st.tabs(["Clustering", "Loss Curves"])
    
    with tab1:
        st.write("Top words in semantic clusters:")
        cluster_words = creator.kmeans.get_cluster_words(creator.vocab)
        c_cols = st.columns(4)
        for k, words in cluster_words.items():
            c_cols[k].metric(f"Cluster {k}", f"{len(words)} words")
            c_cols[k].write(", ".join(words))

    if st.button("Close Dashboard"):
        st.session_state.show_dashboard = False