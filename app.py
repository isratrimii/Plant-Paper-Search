import streamlit as st
import pandas as pd
import math
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os
import base64


nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess(text):
    if not isinstance(text, str):
        return []
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
    tokens = text.split()
    return [stemmer.stem(word) for word in tokens if word not in stop_words]


@st.cache_data
def load_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'plants_dataset .csv')
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        backup_path = os.path.join(current_dir, 'plants_dataset.csv')
        try:
            return pd.read_csv(backup_path)
        except FileNotFoundError:
            st.error("❌ ডাটাসেট ফাইলটি প্রজেক্ট ফোল্ডারে পাওয়া যায়নি!")
            return pd.DataFrame()

df = load_data()


@st.cache_resource
def build_inverted_index(dataframe):
    index = {}
    for idx, row in dataframe.iterrows():
        content = f"{row['title']} {row['abstract']} {row['authors']} {row['subjects']} {row['subject_tags']}"
        tokens = preprocess(content)
        for token in tokens:
            if token not in index:
                index[token] = {}
            index[token][idx] = index[token].get(idx, 0) + 1
    return index

if not df.empty:
    inverted_index = build_inverted_index(df)


def boolean_query(query, index, operator="OR"):
    tokens = preprocess(query)
    if not tokens:
        return set()
    
    if tokens[0] in index:
        result_docs = set(index[tokens[0]].keys())
    else:
        result_docs = set()
        
    for token in tokens[1:]:
        current_docs = set(index[token].keys()) if token in index else set()
        if operator == "AND":
            result_docs = result_docs.intersection(current_docs)
        else:
            result_docs = result_docs.union(current_docs)
    return list(result_docs)


def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

current_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(current_dir, 'rp.jpg')

if os.path.exists(image_path):
    bin_str = get_base64_of_bin_file(image_path)
    bg_css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{bin_str}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
else:
    bg_css = """
    <style>
    .stApp { background-color: #2C3A36; }
    </style>
    """

st.set_page_config(page_title="Scientific Paper Search", layout="centered")
st.markdown(bg_css, unsafe_allow_html=True)


st.markdown("""
    <style>
    h1 { 
        color: #1A2522 !important; 
        text-align: center; 
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
        font-size: 44px; 
        margin-bottom: 2px; 
        font-weight: bold;

        text-shadow: 0px 0px 12px rgba(255, 255, 255, 0.9), 1px 1px 3px rgba(255, 255, 255, 0.8);
    }
    .hover-text { 
        color: #111111; 
        text-align: center; 
        font-weight: bold; 
        font-size: 18px; 
        margin-bottom: 25px;
        text-shadow: 0px 0px 8px rgba(255, 255, 255, 0.9);
    }
    .result-count { 
        color: #A2C4BC; 
        font-size: 32px; 
        margin-top: 20px; 
        margin-bottom: 20px; 
        text-shadow: 1px 1px 3px rgba(0,0,0,0.7);
    }
    .result-box { 
        background-color: rgba(17, 27, 22, 0.88); /
        padding: 20px; 
        border-radius: 8px; 
        margin-bottom: 20px; 
        border-left: 5px solid #A2C4BC; 
        box-shadow: 0 4px 15px rgba(0,0,0,0.6);
    }
    .result-box ul { 
        list-style-type: square; 
        padding-left: 20px; 
        color: #E0E6E4; 
    }
    .result-box li { 
        margin-bottom: 6px; 
        font-size: 15px; 
        line-height: 1.6;
    }
    .result-box b {
        color: #A2C4BC; 
    }
    .result-box a {
        color: #E2C29D !important;
        text-decoration: underline;
    }
    label { 
        color: #A2C4BC !important; 
        font-weight: bold !important; 
        text-shadow: 1px 1px 2px rgba(0,0,0,0.6);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>Scientific Paper Search 📚 🎓</h1>", unsafe_allow_html=True)
st.markdown("<p class='hover-text'>Go ahead, hover over search 🔍</p>", unsafe_allow_html=True)

query = st.text_input("", placeholder="machine learning / soil moisture / automated watering...", label_visibility="collapsed")

col1, col2 = st.columns(2)
with col1:
    algorithm = st.selectbox("Retrieval Algorithm:", ("Boolean Retrieval", "TF-IDF Ranking"))
with col2:
    search_by = st.selectbox("Search by (optional):", ("None", "Author", "Submission Date", "Subject", "Subject Tag", "Title"))


if query and not df.empty:
    tokens = preprocess(query)
    matched_indices = boolean_query(query, inverted_index, operator="OR")
    
    scores = {}
    if algorithm == "Boolean Retrieval":
        scores = {idx: 1.0 for idx in matched_indices}
    else:
        N = len(df)
        for idx in matched_indices:
            score = 0
            for token in tokens:
                if token in inverted_index and idx in inverted_index[token]:
                    tf = 1 + math.log10(inverted_index[token][idx])
                    df_t = len(inverted_index[token])
                    idf = math.log10(N / df_t)
                    score += tf * idf
            scores[idx] = score

    filtered_scores = {}
    if tokens:
        first_token = tokens[0]
        for idx, score in scores.items():
            row = df.iloc[idx]
            
            if search_by == "Author" and first_token not in preprocess(row['authors']): continue
            if search_by == "Title" and first_token not in preprocess(row['title']): continue
            if search_by == "Subject" and first_token not in preprocess(row['subjects']): continue
            if search_by == "Subject Tag" and first_token not in preprocess(row['subject_tags']): continue
            if search_by == "Submission Date" and first_token not in preprocess(row['submitted_date']): continue
            
            filtered_scores[idx] = score
    else:
        filtered_scores = scores

    ranked_results = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
    
    st.markdown(f"<div class='result-count'>{len(ranked_results)} Search Results for \"{query}\"</div>", unsafe_allow_html=True)
    st.markdown("---")
    
    for idx, score in ranked_results:
        row = df.iloc[idx]
        score_display = f" | (TF-IDF Score: {round(score, 4)})" if algorithm == "TF-IDF Ranking" else ""
        
        st.markdown(f"""
        <div class='result-box'>
            <ul>
                <li><b>arXiv ID:</b> {row['arXiv_id']}</li>
                <li><b>Title:</b> {row['title']}</li>
                <li><b>Authors:</b> {row['authors']}</li>
                <li><b>Subjects:</b> {row['subjects']}</li>
                <li><b>Subject Tags:</b> {row['subject_tags']}</li>
                <li><b>Submitted Date:</b> {row['submitted_date']}{score_display}</li>
                <li><b>Abstract:</b> {row['abstract']}</li>
                <li><b>PDF Link:</b> <a href='{row['pdf_link']}' target='_blank'>{row['pdf_link']}</a></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)