import streamlit as st
import time
from datetime import datetime

from agent import (
    is_agent_ready,
    load_faiss_and_metadata,
    fetch_live_news_and_rebuild_index,
    run_digest_pipeline_v2,
    build_eval_report,
    build_agent_trace,
)

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="The Intelligence Digest",
    page_icon="🧠",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM STYLING - OSU INSPIRED
# -------------------------------------------------
st.markdown("""
<style>
    html, body, [class*="css"]  {
        background-color: #f8f5f2 !important;
    }

    .stApp {
        background: linear-gradient(180deg, #fff8f3 0%, #f7efe8 100%) !important;
    }

    header[data-testid="stHeader"] {
        background: #fff8f3 !important;
    }

    section[data-testid="stSidebar"] {
        background: #1f1f1f !important;
    }

    section[data-testid="stSidebar"] * {
        color: #f7f7f7 !important;
    }

    .main-title {
        font-size: 4rem;
        font-weight: 800;
        color: #1f1f1f;
        margin-bottom: 0.15rem;
        line-height: 1.05;
    }

    .subtitle {
        font-size: 1.2rem;
        color: #b3541e;
        margin-top: 0;
        margin-bottom: 1rem;
        font-weight: 500;
    }

    .input-card {
        background: transparent;
        padding: 0;
        border-radius: 0;
        border: none;
        box-shadow: none;
    }

    .digest-card {
        background: white;
        padding: 1.4rem;
        border-radius: 18px;
        box-shadow: 0 4px 14px rgba(31, 31, 31, 0.08);
        border: 1px solid #f0d4c1;
    }

    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 16px;
        box-shadow: 0 4px 14px rgba(31, 31, 31, 0.08);
        border: 1px solid #f0d4c1;
        text-align: center;
        height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .source-card {
        background: #ffffff;
        padding: 1rem 1rem 0.8rem 1rem;
        border-radius: 14px;
        border-left: 6px solid #ff6a13;
        border-top: 1px solid #f0d4c1;
        border-right: 1px solid #f0d4c1;
        border-bottom: 1px solid #f0d4c1;
        box-shadow: 0 2px 10px rgba(31, 31, 31, 0.05);
        margin-bottom: 0.8rem;
    }

    .source-title {
        font-size: 1rem;
        font-weight: 700;
        color: #1f1f1f;
        margin-bottom: 0.2rem;
    }

    .source-meta {
        color: #8b5e3c;
        font-size: 0.88rem;
        margin-bottom: 0.5rem;
    }

    .source-snippet {
        color: #333333;
        font-size: 0.96rem;
        line-height: 1.5;
    }

    .section-label {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1f1f1f;
        margin-bottom: 0.8rem;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #fffaf7 !important;
        color: #1f1f1f !important;
        border: 1px solid #f0d4c1 !important;
    }

    div[data-testid="stButton"] > button {
        background-color: #ff6a13 !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    div[data-testid="stButton"] > button:hover {
        background-color: #e85c0d !important;
        color: white !important;
    }

    .stExpander {
        background: white !important;
        border-radius: 12px !important;
        border: 1px solid #f0d4c1 !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# INITIALIZE SESSION STATE
# -------------------------------------------------
if "agent_loaded" not in st.session_state:
    st.session_state.agent_loaded = False

if "show_ingestion_summary" not in st.session_state:
    st.session_state.show_ingestion_summary = False

if "last_ingestion_stats" not in st.session_state:
    st.session_state.last_ingestion_stats = None

if "last_ingestion_time" not in st.session_state:
    st.session_state.last_ingestion_time = None

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_elapsed" not in st.session_state:
    st.session_state.last_elapsed = None

if "last_action" not in st.session_state:
    st.session_state.last_action = None

# -------------------------------------------------
# INITIALIZE AGENT
# -------------------------------------------------
if not st.session_state.agent_loaded:
    try:
        load_faiss_and_metadata()
        st.session_state.agent_loaded = True
    except Exception:
        st.session_state.agent_loaded = False

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("App Guide")

if st.session_state.agent_loaded and is_agent_ready():
    st.sidebar.success("Agent is ready")
else:
    st.sidebar.warning("Agent is not loaded yet")

st.sidebar.markdown("### How to use")
st.sidebar.markdown("1. Click **Fetch Live AI News** to pull fresh AI articles.")
st.sidebar.markdown("2. Enter your question about AI tools, agents, or trends.")
st.sidebar.markdown("3. Click **Generate Digest** to create the digest and supporting evaluation.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Example prompts")
st.sidebar.markdown("- Latest AI tools for interviews")
st.sidebar.markdown("- AI agent updates this week")
st.sidebar.markdown("- Enterprise AI adoption trends")

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <div class="main-title">🧠 The Intelligence Digest </div>
    <div class="subtitle">
        Real-time insights on AI tools, agents, and trends.
    </div>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# QUERY INPUT
# -------------------------------------------------
st.markdown('<div class="input-card">', unsafe_allow_html=True)

query = st.text_area(
    "Enter your query:",
    "Give me the latest AI tools and AI agents I can talk about in interviews",
    height=110
)

left_spacer, col1, mid_gap, col2, right_spacer = st.columns([0.15, 1, 0.7, 1, 3])

with col1:
    fetch_clicked = st.button("Fetch Live AI News", use_container_width=True)

with col2:
    run_clicked = st.button("Generate Digest", use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------
# FETCH LIVE NEWS + REBUILD INDEX
# -------------------------------------------------
if fetch_clicked:
    with st.spinner("Fetching live articles and rebuilding index..."):
        try:
            stats = fetch_live_news_and_rebuild_index(
                max_per_feed=3,
                min_words=80,
                chunk_size=350,
                overlap=60
            )

            st.session_state.agent_loaded = True
            st.session_state.last_ingestion_stats = stats
            st.session_state.last_ingestion_time = datetime.now().strftime("%b %d, %Y %I:%M %p")
            st.session_state.show_ingestion_summary = True
            st.session_state.last_action = "fetch"

            st.success("Live news refreshed successfully.")

        except Exception as e:
            st.error(f"Error during live ingestion: {e}")

# -------------------------------------------------
# RUN AGENT
# -------------------------------------------------
if run_clicked:
    if not st.session_state.agent_loaded or not is_agent_ready():
        st.error("Agent is not ready. Please click 'Fetch Live AI News' first, or make sure a saved FAISS index exists.")
    else:
        with st.spinner("Generating AI digest..."):
            start_time = time.time()

            try:
                result = run_digest_pipeline_v2(
                    user_query=query,
                    top_k=5,
                    retry_threshold=4.0
                )

                end_time = time.time()
                elapsed = round(end_time - start_time, 2)

                st.session_state.last_result = result
                st.session_state.last_elapsed = elapsed
                st.session_state.show_ingestion_summary = False
                st.session_state.last_action = "run"

            except Exception as e:
                st.error(f"Error while running agent: {e}")

# -------------------------------------------------
# LIGHTWEIGHT INGESTION SUMMARY
# -------------------------------------------------
if (
    st.session_state.get("show_ingestion_summary", False)
    and st.session_state.get("last_action") == "fetch"
    and st.session_state.get("last_ingestion_stats") is not None
):
    stats = st.session_state.last_ingestion_stats
    refresh_time = st.session_state.get("last_ingestion_time", "N/A")

    st.subheader("📥 Live Refresh Summary")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            f'<div class="metric-card"><h4>Fresh Articles Added</h4><h2>{stats.get("live_articles_saved", 0)}</h2></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="metric-card"><h4>Last Updated</h4><h2 style="font-size:1.2rem">{refresh_time}</h2></div>',
            unsafe_allow_html=True
        )

# -------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------
if st.session_state.get("last_result") is not None:
    result = st.session_state.last_result
    elapsed = st.session_state.last_elapsed

    st.write("")

    # -----------------------------------------
    # DIGEST
    # -----------------------------------------
    st.markdown('<div class="digest-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">📊 Digest</div>', unsafe_allow_html=True)
    st.markdown(result["digest"])
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    # -----------------------------------------
    # RETRIEVED SOURCES
    # -----------------------------------------
    st.markdown('<div class="section-label">🔎 Retrieved Sources</div>', unsafe_allow_html=True)

    for i, item in enumerate(result.get("retrieved_chunks", []), start=1):
        title = item.get("title", "Untitled")
        source = item.get("source", "")
        date = item.get("date", "")
        snippet = item.get("chunk_text", "")[:320].strip()

        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-title">{i}. {title}</div>
                <div class="source-meta">Source: {source} &nbsp;&nbsp;|&nbsp;&nbsp; Date: {date}</div>
                <div class="source-snippet">{snippet}...</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # -----------------------------------------
    # ADVANCED DETAILS
    # -----------------------------------------
    with st.expander("Advanced Evaluation Details"):
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Execution", "Judge", "Guardrail", "Eval Report", "Trace"]
        )

        with tab1:
            st.subheader("⏱ Execution")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><h4>Latency (s)</h4><h2>{elapsed}</h2></div>',
                    unsafe_allow_html=True
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><h4>Retrieved Chunks</h4><h2>{len(result.get("retrieved_chunks", []))}</h2></div>',
                    unsafe_allow_html=True
                )
            with m3:
                st.markdown(
                    f'<div class="metric-card"><h4>Retried</h4><h2>{"Yes" if result.get("retried") else "No"}</h2></div>',
                    unsafe_allow_html=True
                )

        with tab2:
            st.subheader("🧪 Judge Evaluation")
            st.json(result["judge"])

        with tab3:
            st.subheader("🛡 Guardrail Check")
            st.json(result["guardrail"])

        with tab4:
            st.subheader("📈 Eval Report")
            eval_rows = build_eval_report(result)
            st.dataframe(eval_rows, use_container_width=True)

        with tab5:
            st.subheader("🧭 Agent Trace")
            trace_rows = build_agent_trace(result)
            st.json(trace_rows)