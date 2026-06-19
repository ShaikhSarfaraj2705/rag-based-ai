import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="Sigma Web Development Assistant",
    page_icon="💻",
    layout="wide"
)

# -------------------- Load Embeddings --------------------
@st.cache_resource
def load_embeddings():
    return joblib.load("embeddings.joblib")

df = load_embeddings()

# -------------------- Embedding Function --------------------
def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )
    return r.json()["embeddings"]


# -------------------- LLM Function --------------------
def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.1:8b",
            "prompt": prompt,
            "stream": False
        }
    )
    return r.json()["response"]


# -------------------- Sidebar --------------------
with st.sidebar:
    st.title("💻 Sigma Course Assistant")
    st.write(
        """
        Ask anything related to **Sigma Web Development Course**.

        The assistant searches through the video subtitles and tells you:
        - 📹 Video Number
        - ⏰ Timestamp
        - 📖 Explanation
        """
    )

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# -------------------- Title --------------------
st.title("🎓 Sigma Web Development Course Assistant")
st.caption("Powered by Ollama + BGE-M3 + Llama3.1")

# -------------------- Chat History --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------- User Input --------------------
query = st.chat_input("Ask your question...")

if query:

    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching course videos..."):

            # Create query embedding
            question_embedding = create_embedding([query])[0]

            # Similarity Search
            similarity = cosine_similarity(
                np.vstack(df["embedding"]),
                [question_embedding]
            ).flatten()

            top_results = 5
            max_idx = similarity.argsort()[::-1][:top_results]

            new_df = df.loc[max_idx]

            prompt = f"""
I'm teaching web development in my Sigma Web Development course.

Here are video subtitle chunks containing:
- title
- video number
- start time
- end time
- subtitle text

{new_df[['title','number','start','end','text']].to_json(orient='records')}

------------------------------------------------------------

User Question:
{query}

Answer naturally.

Mention:
1. Which video contains the answer.
2. Timestamp(s).
3. Explain briefly.
4. Ask the student to watch that video.

If the question is unrelated to the course, politely say you only answer Sigma Web Development course questions.
"""

            answer = inference(prompt)

            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    