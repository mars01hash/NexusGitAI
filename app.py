import os
import warnings
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings(
    "ignore",
    message="torch.utils._pytree._register_pytree_node is deprecated",
    category=UserWarning,
)
from pydantic import SecretStr
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import GithubFileLoader

load_dotenv()

st.set_page_config(
    page_title="NexusGit AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Design System ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Tokens ──────────────────────────────────────────────────────────────── */
:root {
    --bg-base:        #09090B;
    --bg-surface:     #111113;
    --bg-elevated:    #18181B;
    --bg-hover:       #1F1F23;
    --border:         rgba(255,255,255,0.08);
    --border-medium:  rgba(255,255,255,0.12);
    --border-strong:  rgba(255,255,255,0.20);
    --blue:           #3B82F6;
    --blue-hover:     #2563EB;
    --blue-dim:       rgba(59,130,246,0.12);
    --blue-border:    rgba(59,130,246,0.25);
    --text-1:         #FAFAFA;
    --text-2:         #A1A1AA;
    --text-3:         #52525B;
    --green:          #4ADE80;
    --green-dim:      rgba(74,222,128,0.10);
    --green-border:   rgba(74,222,128,0.20);
    --red:            #F87171;
    --red-dim:        rgba(248,113,113,0.10);
    --red-border:     rgba(248,113,113,0.20);
    --amber:          #FBBF24;
    --amber-dim:      rgba(251,191,36,0.10);
    --amber-border:   rgba(251,191,36,0.20);
    --radius-sm:      6px;
    --radius-md:      10px;
    --radius-lg:      14px;
}

/* ── Reset & Base ────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

.stApp {
    background-color: var(--bg-base) !important;
    color: var(--text-1) !important;
}

/* ── Layout ──────────────────────────────────────────────────────────────── */
[data-testid="stSidebar"]        { display: none !important; }
[data-testid="stToolbar"]        { display: none !important; }
header[data-testid="stHeader"]   { display: none !important; }

.main .block-container {
    max-width: 840px !important;
    padding: 0 1.5rem 2rem !important;
    margin: 0 auto !important;
}

/* ── Page Header ─────────────────────────────────────────────────────────── */
.page-header {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0;
    padding: 3.5rem 0 2.25rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
    text-align: center;
}

.brand-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 50px;
    height: 50px;
    background: linear-gradient(140deg, #3B82F6 0%, #6366F1 100%);
    border-radius: var(--radius-lg);
    font-size: 1.375rem;
    margin-bottom: 1rem;
    box-shadow: 0 0 0 1px rgba(255,255,255,0.08), 0 8px 20px rgba(59,130,246,0.28);
}

.page-title {
    font-size: 1.625rem;
    font-weight: 700;
    color: var(--text-1);
    letter-spacing: -0.03em;
    line-height: 1.2;
    margin: 0 0 0.375rem;
}

.page-subtitle {
    font-size: 0.9375rem;
    color: var(--text-2);
    font-weight: 400;
    line-height: 1.55;
    margin: 0;
}

/* ── Stat Cards ──────────────────────────────────────────────────────────── */
.stats-row {
    display: flex;
    gap: 10px;
    margin-bottom: 1.75rem;
}

.stat-card {
    flex: 1;
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 0.875rem 1.125rem;
    transition: border-color 0.15s;
}

.stat-card:hover { border-color: var(--border-medium); }

.stat-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-1);
    letter-spacing: -0.025em;
    line-height: 1;
    margin-bottom: 3px;
}

.stat-label {
    font-size: 0.6875rem;
    font-weight: 500;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

/* ── Section Label ───────────────────────────────────────────────────────── */
.section-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.75rem;
}

/* ── Expander ────────────────────────────────────────────────────────────── */
.stExpander {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-lg) !important;
    overflow: hidden !important;
    margin-bottom: 1.75rem !important;
    box-shadow: none !important;
}

div[data-testid="stExpander"] details summary {
    font-size: 0.9375rem !important;
    font-weight: 600 !important;
    color: var(--text-1) !important;
    padding: 0.875rem 1.125rem !important;
    background: var(--bg-surface) !important;
    border-bottom: 1px solid transparent !important;
    transition: background 0.15s !important;
}

div[data-testid="stExpander"] details[open] summary {
    border-bottom-color: var(--border) !important;
}

div[data-testid="stExpander"] details summary:hover {
    background: var(--bg-elevated) !important;
}

div[data-testid="stExpander"] details > div {
    padding: 1.125rem 1.25rem !important;
}

/* ── Form Labels ─────────────────────────────────────────────────────────── */
.stTextInput > label,
.stSelectbox > label,
.stRadio > label {
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    color: var(--text-2) !important;
    margin-bottom: 3px !important;
    letter-spacing: 0 !important;
}

/* ── Text Inputs ─────────────────────────────────────────────────────────── */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stTextArea > div > div > textarea {
    background: var(--bg-base) !important;
    border: 1px solid var(--border-medium) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-1) !important;
    font-size: 0.875rem !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px var(--blue-dim) !important;
    outline: none !important;
}

.stTextInput > div > div > input::placeholder,
.stTextArea > div > div > textarea::placeholder {
    color: var(--text-3) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    border-radius: var(--radius-sm) !important;
    letter-spacing: 0 !important;
    transition: all 0.15s ease !important;
    cursor: pointer !important;
    line-height: 1 !important;
}

/* Primary */
[data-testid="baseButton-primary"],
.stButton > button[kind="primary"] {
    background: var(--blue) !important;
    color: #fff !important;
    border: none !important;
    padding: 0.5625rem 1.125rem !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.3) !important;
}
[data-testid="baseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background: var(--blue-hover) !important;
    box-shadow: 0 4px 14px rgba(59,130,246,0.35) !important;
    transform: translateY(-1px) !important;
}
[data-testid="baseButton-primary"]:active,
.stButton > button[kind="primary"]:active {
    transform: translateY(0) !important;
}

/* Secondary / outline */
[data-testid="baseButton-secondary"],
.stButton > button[kind="secondary"] {
    background: transparent !important;
    color: var(--text-2) !important;
    border: 1px solid var(--border-medium) !important;
    padding: 0.375rem 0.75rem !important;
}
[data-testid="baseButton-secondary"]:hover,
.stButton > button[kind="secondary"]:hover {
    background: var(--bg-elevated) !important;
    border-color: var(--border-strong) !important;
    color: var(--text-1) !important;
}

/* ── Radio Buttons ───────────────────────────────────────────────────────── */
.stRadio > div { gap: 8px !important; flex-wrap: wrap !important; }

.stRadio > div > label {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border-medium) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.375rem 0.875rem !important;
    font-size: 0.875rem !important;
    color: var(--text-2) !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
}

.stRadio > div > label:hover {
    border-color: var(--border-strong) !important;
    color: var(--text-1) !important;
}

/* ── Selectbox ───────────────────────────────────────────────────────────── */
.stSelectbox > div > div {
    background: var(--bg-base) !important;
    border: 1px solid var(--border-medium) !important;
    border-radius: var(--radius-sm) !important;
}

/* ── Divider ─────────────────────────────────────────────────────────────── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.25rem 0 !important;
}

/* ── Chat Messages ───────────────────────────────────────────────────────── */
.stChatMessage {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 1.125rem 0 1.125rem 1rem !important;
    margin-bottom: 0 !important;
    position: relative !important;
    animation: fadeUp 0.25s ease-out !important;
}

.stChatMessage:last-of-type {
    border-bottom: none !important;
}

/* User message — blue left accent + very faint wash */
.stChatMessage:has([data-testid="chatAvatarIcon-user"]) {
    background: rgba(59,130,246,0.04) !important;
    border-left: 2px solid var(--blue) !important;
    padding-left: 1.25rem !important;
}

/* AI message — indigo→cyan gradient left accent */
.stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) {
    border-left: 2px solid transparent !important;
    background-image:
        linear-gradient(var(--bg-base), var(--bg-base)),
        linear-gradient(180deg, #6366F1 0%, #3B82F6 50%, #22D3EE 100%) !important;
    background-origin: border-box !important;
    background-clip: padding-box, border-box !important;
    padding-left: 1.25rem !important;
}

/* Avatar icon sizing */
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {
    width: 28px !important;
    height: 28px !important;
    border-radius: 7px !important;
    font-size: 0.875rem !important;
    flex-shrink: 0 !important;
}

[data-testid="chatAvatarIcon-user"] {
    background: var(--blue-dim) !important;
    border: 1px solid var(--blue-border) !important;
}

[data-testid="chatAvatarIcon-assistant"] {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(34,211,238,0.15)) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
}

/* ── Chat Section Header ─────────────────────────────────────────────────── */
.chat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.875rem;
}

.chat-label {
    font-size: 0.6875rem;
    font-weight: 600;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.rag-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(34,211,238,0.08));
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 20px;
    padding: 0.1875rem 0.625rem;
    font-size: 0.625rem;
    font-weight: 600;
    color: #A5B4FC;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.rag-dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #22D3EE;
    box-shadow: 0 0 5px #22D3EE;
    animation: pulseDot 2s ease-in-out infinite;
}

/* ── Neural Empty State ──────────────────────────────────────────────────── */
.neural-empty {
    text-align: center;
    padding: 4rem 2rem;
}

.neural-rings {
    position: relative;
    width: 88px;
    height: 88px;
    margin: 0 auto 1.5rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

.n-ring {
    position: absolute;
    border-radius: 50%;
    border: 1px solid;
    animation: ringPulse 3s ease-in-out infinite;
}

.n-ring-1 { width: 88px; height: 88px; border-color: rgba(99,102,241,0.20); animation-delay: 0s; }
.n-ring-2 { width: 62px; height: 62px; border-color: rgba(59,130,246,0.30); animation-delay: 0.6s; }
.n-ring-3 { width: 38px; height: 38px; border-color: rgba(34,211,238,0.40); animation-delay: 1.2s; }

.n-core {
    font-size: 1.125rem;
    z-index: 1;
    position: relative;
}

.neural-empty-title {
    font-size: 0.9375rem;
    font-weight: 600;
    color: var(--text-2);
    margin-bottom: 0.5rem;
    letter-spacing: -0.01em;
}

.neural-empty-body {
    font-size: 0.8125rem;
    color: var(--text-3);
    line-height: 1.7;
    max-width: 320px;
    margin: 0 auto;
}

/* ── Suggestion Chips ────────────────────────────────────────────────────── */
.suggestion-label {
    font-size: 0.6875rem;
    font-weight: 600;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.625rem;
}

/* override secondary button style for chips */
.chip-row [data-testid="baseButton-secondary"],
.chip-row .stButton > button[kind="secondary"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-medium) !important;
    color: var(--text-2) !important;
    font-size: 0.75rem !important;
    padding: 0.3125rem 0.75rem !important;
    border-radius: 20px !important;
    transition: all 0.15s !important;
}

.chip-row [data-testid="baseButton-secondary"]:hover,
.chip-row .stButton > button[kind="secondary"]:hover {
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(34,211,238,0.08)) !important;
    border-color: rgba(99,102,241,0.35) !important;
    color: #A5B4FC !important;
}

@keyframes ringPulse {
    0%, 100% { transform: scale(1);    opacity: 0.5; }
    50%       { transform: scale(1.06); opacity: 1;   }
}

@keyframes pulseDot {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.3; }
}

/* ── Chat Input — unfix from viewport bottom ─────────────────────────────── */
[data-testid="stBottom"] {
    position: relative !important;
    bottom: auto !important;
    padding-bottom: 0 !important;
    background: none !important;
    box-shadow: none !important;
}

[data-testid="stBottom"] > div {
    position: relative !important;
    bottom: auto !important;
    max-width: 840px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

[data-testid="stChatInputContainer"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-medium) !important;
    border-radius: var(--radius-md) !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}

[data-testid="stChatInputContainer"]:focus-within {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px var(--blue-dim) !important;
}

[data-testid="stChatInputContainer"] textarea {
    background: transparent !important;
    color: var(--text-1) !important;
    font-size: 0.9375rem !important;
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stChatInputContainer"] textarea::placeholder {
    color: var(--text-3) !important;
}

/* ── Alerts ──────────────────────────────────────────────────────────────── */
.stSuccess > div {
    background: var(--green-dim) !important;
    border: 1px solid var(--green-border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--green) !important;
    font-size: 0.875rem !important;
}

.stError > div {
    background: var(--red-dim) !important;
    border: 1px solid var(--red-border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--red) !important;
    font-size: 0.875rem !important;
}

.stWarning > div {
    background: var(--amber-dim) !important;
    border: 1px solid var(--amber-border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--amber) !important;
    font-size: 0.875rem !important;
}

/* ── Spinner ─────────────────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: var(--blue) !important; }

/* ── Code ────────────────────────────────────────────────────────────────── */
code {
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    font-size: 0.8125rem !important;
    color: #93C5FD !important;
    background: rgba(147,197,253,0.10) !important;
    padding: 0.125rem 0.3125rem !important;
    border-radius: 4px !important;
}

pre {
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    background: #0D1117 !important;
    border: 1px solid var(--border-medium) !important;
    border-radius: var(--radius-sm) !important;
    padding: 1rem 1.25rem !important;
    overflow-x: auto !important;
    font-size: 0.8125rem !important;
    line-height: 1.6 !important;
}

/* ── Empty State ─────────────────────────────────────────────────────────── */
.empty-state {
    text-align: center;
    padding: 4.5rem 2rem;
}

.empty-icon {
    font-size: 2rem;
    opacity: 0.3;
    display: block;
    margin-bottom: 0.875rem;
}

.empty-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-2);
    margin-bottom: 0.4rem;
}

.empty-body {
    font-size: 0.875rem;
    color: var(--text-3);
    line-height: 1.65;
    max-width: 300px;
    margin: 0 auto;
}

/* ── Suggestion Label ────────────────────────────────────────────────────── */
.suggestion-label {
    font-size: 0.6875rem;
    font-weight: 600;
    color: var(--text-3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}

/* ── Footer ──────────────────────────────────────────────────────────────── */
.page-footer {
    border-top: 1px solid var(--border);
    margin-top: 3rem;
    padding: 1.5rem 0 2rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.625rem;
}

.footer-brand {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--text-2);
    letter-spacing: -0.01em;
}

.footer-brand-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    background: linear-gradient(140deg, #3B82F6 0%, #6366F1 100%);
    border-radius: 5px;
    font-size: 0.625rem;
}

.footer-meta {
    display: flex;
    align-items: center;
    gap: 1rem;
    font-size: 0.6875rem;
    color: var(--text-3);
    letter-spacing: 0.02em;
}

.footer-meta a {
    color: var(--text-3);
    text-decoration: none;
    transition: color 0.15s;
}

.footer-meta a:hover { color: var(--text-2); }

.footer-dot {
    width: 3px;
    height: 3px;
    border-radius: 50%;
    background: var(--text-3);
    opacity: 0.4;
    display: inline-block;
}

.footer-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.1875rem 0.625rem;
    font-size: 0.625rem;
    font-weight: 500;
    color: var(--text-3);
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.badge-dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 4px var(--green);
    flex-shrink: 0;
}

/* ── Animations ──────────────────────────────────────────────────────────── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(5px); }
    to   { opacity: 1; transform: translateY(0);   }
}
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages     = []
if "vector_db"    not in st.session_state: st.session_state.vector_db    = None
if "loaded_repos" not in st.session_state: st.session_state.loaded_repos = []
if "total_files"  not in st.session_state: st.session_state.total_files  = 0


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="brand-mark">⚡</div>
    <h1 class="page-title">NexusGit AI</h1>
    <p class="page-subtitle">Ask questions about any GitHub repository using AI</p>
</div>
""", unsafe_allow_html=True)


# ── Stats ─────────────────────────────────────────────────────────────────────
n_repos = len(st.session_state.loaded_repos)
n_files = st.session_state.total_files
n_msgs  = len(st.session_state.messages)

st.markdown(f"""
<div class="stats-row">
    <div class="stat-card">
        <div class="stat-value">{n_repos}</div>
        <div class="stat-label">Repos Indexed</div>
    </div>
    <div class="stat-card">
        <div class="stat-value">{n_files}</div>
        <div class="stat-label">Files Indexed</div>
    </div>
    <div class="stat-card">
        <div class="stat-value">{n_msgs}</div>
        <div class="stat-label">Messages</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Configuration Panel ───────────────────────────────────────────────────────
with st.expander("⚙️  Configuration", expanded=st.session_state.vector_db is None):
    col1, col2 = st.columns(2, gap="medium")

    # Pre-initialise so both branches are always bound
    api_key    = ""
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name = "gpt-3.5-turbo"

    with col1:
        st.markdown('<p class="section-label">AI Provider</p>', unsafe_allow_html=True)
        backend_provider = st.radio(
            "Provider", ["OpenAI", "Ollama (Local)"],
            horizontal=True, label_visibility="collapsed",
        )
        if backend_provider == "OpenAI":
            api_key    = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
            model_name = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4-turbo", "gpt-4o"])
        else:
            ollama_url = st.text_input("Ollama URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
            model_name = st.text_input("Model Name", value="llama3:instruct")

    with col2:
        st.markdown('<p class="section-label">Repository</p>', unsafe_allow_html=True)
        github_token = st.text_input("GitHub Token", value=os.getenv("GITHUB_TOKEN", ""), type="password")
        repo_url     = st.text_input("Repository", placeholder="owner/repo")

        if st.button("Index Repository", type="primary", use_container_width=True):
            if not repo_url or not github_token:
                st.warning("Repository path and GitHub token are required.")
            else:
                with st.spinner("Indexing repository..."):
                    try:
                        if backend_provider == "OpenAI":
                            embeddings = OpenAIEmbeddings(api_key=SecretStr(api_key))
                        else:
                            embeddings = OllamaEmbeddings(model=model_name, base_url=ollama_url)

                        loader = GithubFileLoader(
                            repo=repo_url,
                            access_token=github_token,
                            github_api_url="https://api.github.com",
                            file_filter=lambda path: path.endswith(".py"),
                        )
                        docs  = loader.load()
                        texts = RecursiveCharacterTextSplitter(
                            chunk_size=1000, chunk_overlap=100
                        ).split_documents(docs)

                        st.session_state.vector_db = FAISS.from_documents(texts, embeddings)
                        st.session_state.loaded_repos.append(repo_url)
                        st.session_state.total_files += len(docs)
                        st.success(f"Indexed {len(docs)} files from `{repo_url}`.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to index repository: {e}")


# ── Chat Area ─────────────────────────────────────────────────────────────────
st.divider()

if not st.session_state.vector_db and not st.session_state.messages:
    st.markdown("""
    <div class="neural-empty">
        <div class="neural-rings">
            <div class="n-ring n-ring-1"></div>
            <div class="n-ring n-ring-2"></div>
            <div class="n-ring n-ring-3"></div>
            <span class="n-core">🧠</span>
        </div>
        <p class="neural-empty-title">Neural RAG Engine Ready</p>
        <p class="neural-empty-body">Index a GitHub repository to activate semantic search — then ask about model architecture, training pipelines, data preprocessing, or any part of the codebase.</p>
    </div>
    """, unsafe_allow_html=True)

# Suggestion chips (only visible after a repo is indexed)
if st.session_state.vector_db:
    st.markdown("""
    <div class="chat-header">
        <span class="chat-label">Conversation</span>
        <span class="rag-badge"><span class="rag-dot"></span>RAG Active</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<p class="suggestion-label">Try asking</p>', unsafe_allow_html=True)
    suggestions = [
        "Explain model architecture",
        "Analyze training pipeline",
        "Find ML dependencies",
        "Show evaluation metrics",
    ]
    st.markdown('<div class="chip-row">', unsafe_allow_html=True)
    chip_cols = st.columns(len(suggestions))
    for i, sug in enumerate(suggestions):
        if chip_cols[i].button(sug, key=f"sug_{i}", type="secondary", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": sug})
    st.markdown('</div>', unsafe_allow_html=True)

# Chat history
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🧠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask about models, training pipelines, architecture…"):
    st.chat_message("user", avatar="👤").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    if st.session_state.vector_db is None:
        with st.chat_message("assistant", avatar="🧠"):
            st.warning("No repository indexed. Configure and index a repository first.")
    else:
        with st.chat_message("assistant", avatar="🧠"):
            container = st.empty()
            with st.spinner("Retrieving context & generating response…"):
                try:
                    if backend_provider == "OpenAI":
                        llm = ChatOpenAI(model=model_name, temperature=0.3, api_key=SecretStr(api_key))
                    else:
                        llm = ChatOllama(model=model_name, base_url=ollama_url, temperature=0.3)

                    retriever   = st.session_state.vector_db.as_retriever()
                    prompt_tpl  = ChatPromptTemplate.from_template(
                        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
                    )

                    def format_docs(docs):
                        return "\n\n".join(d.page_content for d in docs)

                    chain    = (
                        {"context": retriever | format_docs, "question": RunnablePassthrough()}
                        | prompt_tpl | llm | StrOutputParser()
                    )
                    response = chain.invoke(prompt)
                    container.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    container.error(f"Error: {e}")


# ── Toolbar ───────────────────────────────────────────────────────────────────
if st.session_state.messages:
    st.divider()
    col_btn, _ = st.columns([1, 5])
    if col_btn.button("Clear Conversation", type="secondary"):
        st.session_state.messages = []
        st.rerun()


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-footer">
    <div class="footer-brand">
        <span class="footer-brand-icon">⚡</span>
        NexusGit AI
        <span class="footer-badge"><span class="badge-dot"></span>v2.0</span>
    </div>
    <div class="footer-meta">
        <span>Built with LangChain &amp; FAISS</span>
        <span class="footer-dot"></span>
        <span>RAG-powered code analysis</span>
        <span class="footer-dot"></span>
        <a href="https://github.com" target="_blank">GitHub</a>
    </div>
</div>
""", unsafe_allow_html=True)
