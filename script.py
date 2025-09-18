# cord19_analysis.py
# --------------------------------------------------------
# CORD-19 Metadata Analysis
# Parts 1–3: Loading, cleaning, analysis, and visualization
# --------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import os
from collections import Counter
import re

# --- Part 1: Data Loading and Basic Exploration ---

# Load metadata.csv (make sure the file is in the same folder)
fn = "metadata.csv"
if not os.path.exists(fn):
    raise FileNotFoundError(f"{fn} not found. Please download metadata.csv first.")

df = pd.read_csv(fn, low_memory=False)   # low_memory avoids dtype warnings on large files

# Show dataset shape (rows, columns)
print("Shape:", df.shape)

# Preview first few rows
print(df.head())

# Print column info (data types, non-null counts)
print(df.info())

# Check missing values in important columns
important_cols = ['cord_uid', 'sha', 'source_x', 'title', 'abstract', 'publish_time', 'journal']
missing_summary = df[important_cols].isna().sum().sort_values(ascending=False)
print("Missing values (important cols):")
print(missing_summary)

# Basic stats for numerical columns
print(df.describe(include=[np.number]).T)

# --- Part 2: Data Cleaning and Preparation ---

clean = df.copy()

# Convert publish_time to datetime
clean['publish_time'] = pd.to_datetime(clean['publish_time'], errors='coerce')

# Extract year for time-based analysis
clean['pub_year'] = clean['publish_time'].dt.year

# Add new column: abstract word count
def word_count(text):
    if pd.isna(text): return 0
    return len(str(text).split())

clean['abstract_word_count'] = clean['abstract'].apply(word_count)

# Identify columns with many missing values
missing_frac = clean.isna().mean().sort_values(ascending=False)
print("Columns by missing fraction (top 20):")
print(missing_frac.head(20))

# Drop columns with >90% missing values (too sparse to be useful)
cols_to_drop = missing_frac[missing_frac > 0.9].index.tolist()
print("Dropping columns with >90% missing:", cols_to_drop)
clean = clean.drop(columns=cols_to_drop)

# Drop rows missing essential fields (title, source_x)
clean = clean.dropna(subset=['title', 'source_x']).reset_index(drop=True)

# Add flag whether an abstract exists
clean['has_abstract'] = clean['abstract'].notna()

# --- Part 3: Data Analysis and Visualization ---

# Count papers by year
year_counts = clean['pub_year'].value_counts(dropna=True).sort_index()
print("Counts by year:")
print(year_counts.tail(20))

# Plot papers per year
plt.figure(figsize=(10,5))
year_counts.plot(kind='line', marker='o')
plt.title("CORD-19: Papers by Publication Year")
plt.xlabel("Year")
plt.ylabel("Number of papers")
plt.grid(True)
plt.tight_layout()
plt.savefig("papers_by_year.png")
plt.show()

# Top journals
top_journals = clean['journal'].value_counts().head(20)
print("Top journals:")
print(top_journals.head(10))

plt.figure(figsize=(10,6))
top_journals.plot(kind='bar')
plt.title("Top 20 Journals by Paper Count")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("top_journals.png")
plt.show()

# Most frequent words in titles
stopwords = set(STOPWORDS) | {"covid","covid-19","sars-cov-2","coronavirus","study","analysis","using","effect"}

def tokenize_title(t):
    if pd.isna(t): return []
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s-]", " ", t)
    words = t.split()
    return [w for w in words if len(w) > 2 and w not in stopwords]

# Build frequency counter
all_words = Counter()
for t in clean['title'].dropna().astype(str):
    all_words.update(tokenize_title(t))

print("Top title words:", all_words.most_common(20))

# Word cloud of titles
wc_text = " ".join([" ".join(tokenize_title(t)) for t in clean['title'].dropna().astype(str)])
wc = WordCloud(width=1200, height=600, background_color="white", stopwords=stopwords).generate(wc_text)
plt.figure(figsize=(15,7.5))
plt.imshow(wc, interpolation='bilinear')
plt.axis("off")
plt.tight_layout()
plt.savefig("title_wordcloud.png")
plt.show()

# Distribution of papers by source (source_x)
source_counts = clean['source_x'].value_counts().head(20)
plt.figure(figsize=(10,6))
source_counts.plot(kind='bar')
plt.title("Top Sources in Metadata (source_x)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("source_counts.png")
plt.show()

# Save a cleaned sample for quick inspection
clean.sample(500).to_csv("cord19_clean_sample.csv", index=False)
print("Saved sample to cord19_clean_sample.csv")



# streamlit_app.py
# --------------------------------------------------------
# CORD-19 Metadata Streamlit App
# Part 4: Interactive dashboard with filters & plots
# --------------------------------------------------------

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import re

# Configure Streamlit page
st.set_page_config(page_title="CORD-19 Explorer", layout="wide")

# --- Load Data ---
@st.cache_data   # cache to avoid reloading on every interaction
def load_data(path="metadata.csv"):
    df = pd.read_csv(path, low_memory=False)
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['pub_year'] = df['publish_time'].dt.year
    df['abstract_word_count'] = df['abstract'].fillna("").astype(str).apply(lambda x: len(x.split()))
    return df

st.title("CORD-19 Explorer")
st.write("Interactive exploration of the COVID-19 research metadata (`metadata.csv`).")

df = load_data()

# --- Sidebar Filters ---
st.sidebar.header("Filters")

# Year range filter
years = sorted(df['pub_year'].dropna().unique())
year_min, year_max = int(min(years)), int(max(years))
year_range = st.sidebar.slider("Publication year range", year_min, year_max, (year_min, year_max))

# Journal filter
journals = df['journal'].dropna().value_counts().head(50).index.tolist()
selected_journal = st.sidebar.selectbox("Select journal (or All)", ["All"] + journals)

# Source filter
sources = df['source_x'].dropna().value_counts().index.tolist()
selected_source = st.sidebar.selectbox("Select source (or All)", ["All"] + sources[:20])

# --- Apply Filters ---
mask = df['pub_year'].between(year_range[0], year_range[1])
if selected_journal != "All":
    mask &= df['journal'] == selected_journal
if selected_source != "All":
    mask &= df['source_x'] == selected_source

filtered = df[mask]

# --- Summary Metrics ---
st.subheader("Summary")
col1, col2, col3 = st.columns(3)
col1.metric("Total papers (filtered)", int(filtered.shape[0]))
col2.metric("Avg abstract words", round(filtered['abstract_word_count'].mean(), 1))
col3.metric("With abstract", f"{int(filtered['abstract'].notna().mean()*100)}%")

# --- Papers by Year Plot ---
papers_by_year = filtered['pub_year'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8,4))
papers_by_year.plot(ax=ax, marker='o')
ax.set_xlabel("Year")
ax.set_ylabel("Count")
ax.set_title("Papers by Year (filtered)")
st.pyplot(fig)

# --- Top Journals ---
st.subheader("Top Journals (filtered)")
top_j = filtered['journal'].value_counts().head(15)
st.bar_chart(top_j)

# --- Title Word Cloud ---
st.subheader("Title Wordcloud (filtered)")
stopwords = set(STOPWORDS) | {"covid","covid-19","sars-cov-2","coronavirus"}
def tokenize_title(t):
    if pd.isna(t): return []
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s-]", " ", t)
    return [w for w in t.split() if len(w)>2 and w not in stopwords]

wc_text = " ".join([" ".join(tokenize_title(t)) for t in filtered['title'].dropna().astype(str)])
if wc_text.strip()=="":
    st.write("No title text for the current filter.")
else:
    wc = WordCloud(width=800, height=400, background_color="white", stopwords=stopwords).generate(wc_text)
    fig2, ax2 = plt.subplots(figsize=(10,5))
    ax2.imshow(wc, interpolation='bilinear')
    ax2.axis('off')
    st.pyplot(fig2)

# --- Data Sample ---
st.subheader("Sample Data (first 200 rows of filtered set)")
st.dataframe(filtered.head(200).loc[:, ['cord_uid','title','journal','publish_time','source_x','abstract']])
