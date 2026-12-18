"""BookFinder: Streamlit interface for the search engine built in BookFinder_Simple.ipynb."""
import html
import json
import math

import time

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import LancasterStemmer
from nltk.tokenize import word_tokenize

for name in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(name, quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = LancasterStemmer()                      # best setting from Step 10


def preprocess(text):
    words = [w.lower() for w in word_tokenize(text) if w.isalpha()]
    return [stemmer.stem(w) for w in words if w not in stop_words]


@st.cache_resource
def load_engine():
    with open("documents.json", encoding="utf-8") as f:
        books = json.load(f)
    docs = [preprocess(b["title"] + " " + b["description"]) for b in books]

    index = {}                                    # term -> {doc_id: tf}
    for doc_id, words in enumerate(docs):
        for word in words:
            index.setdefault(word, {})
            index[word][doc_id] = index[word].get(doc_id, 0) + 1

    N = len(books)
    vectors = [{} for _ in range(N)]              # TF-IDF vectors
    for term, postings in index.items():
        for doc_id, tf in postings.items():
            vectors[doc_id][term] = (1 + math.log10(tf)) * math.log10(N / len(postings))
    average_length = sum(len(d) for d in docs) / N
    return books, docs, index, vectors, average_length


books, docs, index, vectors, average_length = load_engine()
N = len(books)


def bm25(query, k1=1.5, b=0.75):
    scores = {}
    for term in set(preprocess(query)):
        postings = index.get(term, {})
        idf = math.log((N - len(postings) + 0.5) / (len(postings) + 0.5) + 1)
        for doc_id, tf in postings.items():
            norm = k1 * (1 - b + b * len(docs[doc_id]) / average_length)
            scores[doc_id] = scores.get(doc_id, 0) + idf * tf * (k1 + 1) / (tf + norm)
    return sorted(scores.items(), key=lambda s: s[1], reverse=True)


def cosine_rank(query):
    words = preprocess(query)
    q = {w: (1 + math.log10(words.count(w))) * math.log10(N / len(index[w]))
         for w in set(words) if w in index}
    if not q:
        return []
    q_length = math.sqrt(sum(v * v for v in q.values()))
    results = []
    for doc_id, d in enumerate(vectors):
        dot = sum(q[t] * d.get(t, 0) for t in q)
        if dot > 0:
            results.append((doc_id, dot / (q_length * math.sqrt(sum(v * v for v in d.values())))))
    return sorted(results, key=lambda s: s[1], reverse=True)


st.set_page_config(page_title="BookFinder", page_icon="📚", layout="centered")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none;}
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {text-align: center; padding: 1.2rem 0 0.4rem;}
.hero h1 {font-size: 3.2rem; font-weight: 800; margin: 0;
  background: linear-gradient(90deg, #FF5C93, #FF8DB5);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #9FB0E3; font-size: 1.05rem; margin: 0.3rem 0 0;}
.stats {display: flex; gap: 10px; justify-content: center; margin: 1rem 0 0.6rem; flex-wrap: wrap;}
.stat {background: #111C45; border: 1px solid #22336E; border-radius: 999px; padding: 5px 14px;
  color: #D3DCFA; font-size: 0.85rem;}
.stat b {color: #FF5C93;}
[data-testid="stTextInput"] input {border-radius: 14px; border: 1.5px solid #2C4080; background: #111C45;
  padding: 0.85rem 1rem; font-size: 1.05rem;}
[data-testid="stTextInput"] input:focus {border-color: #FF5C93; box-shadow: 0 0 0 3px rgba(255,92,147,.22);}
.stButton button {border-radius: 999px; border: 1px solid #2C4080; background: #111C45; color: #D3DCFA;
  font-size: 0.85rem; transition: all .15s;}
.stButton button:hover {border-color: #FF5C93; color: #FF5C93; transform: translateY(-1px);}
.summary {color: #9FB0E3; margin: 1rem 0 0.6rem; font-size: 0.95rem;}
.summary b {color: #FF5C93;}
.card {display: flex; gap: 16px; background: linear-gradient(160deg, #14214F, #0F1A40);
  border: 1px solid #22336E; border-radius: 18px; padding: 18px 20px; margin-bottom: 14px;
  transition: transform .15s, border-color .15s, box-shadow .15s;}
.card:hover {transform: translateY(-3px); border-color: #FF5C93; box-shadow: 0 10px 28px rgba(0,0,0,.35);}
.rank {flex: 0 0 40px; height: 40px; border-radius: 12px; display: flex; align-items: center;
  justify-content: center; font-weight: 800; color: #0A1230; background: linear-gradient(135deg, #FF5C93, #FF8DB5);}
.body {flex: 1; min-width: 0;}
.title {font-size: 1.12rem; font-weight: 700; color: #FF8DB5; text-decoration: none;}
.title:hover {color: #FFC2D8;}
.pill {display: inline-block; border-radius: 999px; padding: 2px 12px; font-size: 0.75rem; font-weight: 600; margin: 6px 0;}
.desc {color: #B9C7EE; font-size: 0.93rem; line-height: 1.55; margin: 4px 0 8px;}
.bar {height: 6px; border-radius: 99px; background: #1C2A5E; overflow: hidden;}
.bar div {height: 100%; border-radius: 99px; background: linear-gradient(90deg, #FF5C93, #FF8DB5);}
.score {color: #8497CF; font-size: 0.78rem; margin-top: 4px;}
details {margin-top: 8px; color: #B9C7EE; font-size: 0.9rem;}
summary {cursor: pointer; color: #FF8DB5; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

COLORS = ["#FF5C93", "#FF8DB5", "#B794F6", "#7FA8FF", "#5CD6FF", "#F78FD0", "#9AA8FF", "#FFA6C9"]


def pill(category):
    color = COLORS[sum(map(ord, category)) % len(COLORS)]
    return f'<span class="pill" style="background:{color}26; color:{color}; border:1px solid {color}55">{html.escape(category)}</span>'


def card(rank, book, score, best_score):
    title, url = html.escape(book["title"]), html.escape(book["url"])
    short = html.escape(book["description"][:230]) + " ..."
    full = html.escape(book["description"])
    width = int(100 * score / best_score)
    return f"""
<div class="card">
  <div class="rank">{rank}</div>
  <div class="body">
    <a class="title" href="{url}" target="_blank">{title}</a><br>
    {pill(book["category"])}
    <div class="desc">{short}</div>
    <div class="bar"><div style="width:{width}%"></div></div>
    <div class="score">Score {score:.3f}</div>
    <details><summary>Read full description</summary><p class="desc">{full}</p></details>
  </div>
</div>"""


all_categories = sorted({b["category"] for b in books})

st.markdown(f"""
<div class="hero"><h1>📚 BookFinder</h1><p>Find your next read by describing it in your own words</p></div>
<div class="stats">
  <span class="stat"><b>{N}</b> books</span>
  <span class="stat"><b>{len(all_categories)}</b> categories</span>
  <span class="stat">BM25 + TF-IDF</span>
</div>""", unsafe_allow_html=True)

st.text_input("Search", key="query", placeholder="Try: a detective investigates a murder...", label_visibility="collapsed")

examples = ["detective investigates a murder", "love story romance", "space aliens future technology"]
columns = st.columns(len(examples))
for column, example in zip(columns, examples):
    column.button(example, use_container_width=True, on_click=lambda e=example: st.session_state.update(query=e))

with st.expander("⚙️ Search options"):
    option_cols = st.columns(3)
    method = option_cols[0].radio("Ranking function", ["BM25", "TF-IDF + cosine"])
    top = option_cols[1].slider("Number of results", 1, 20, 5)
    categories = option_cols[2].multiselect("Categories", all_categories)

query = st.session_state.get("query", "")

if query:
    start = time.time()
    results = bm25(query) if method == "BM25" else cosine_rank(query)
    if categories:
        results = [r for r in results if books[r[0]]["category"] in categories]
    elapsed = (time.time() - start) * 1000

    if not results:
        st.warning("No books matched this query. Try different words.")
    else:
        st.markdown(
            f'<div class="summary"><b>{len(results)}</b> books matched in {elapsed:.0f} ms. '
            f'Showing the top <b>{min(top, len(results))}</b>.</div>', unsafe_allow_html=True)
        best_score = results[0][1]
        for rank, (doc_id, score) in enumerate(results[:top], 1):
            st.markdown(card(rank, books[doc_id], score, best_score), unsafe_allow_html=True)
else:
    st.info("Type what you are looking for, or tap one of the examples above.")
