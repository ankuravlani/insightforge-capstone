"""
InsightForge — AI-Powered Business Intelligence Assistant
Streamlit UI  |  Part 2 of the Capstone Project
"""

import os
import glob
import warnings
import pandas as pd
from langchain_core.messages import HumanMessage, AIMessage
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsightForge – AI Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .big-title  {font-size:2.2rem; font-weight:700; color:#1f4e79;}
  .sub-title  {font-size:1rem;   color:#555;      margin-bottom:1.5rem;}
  .kpi-card   {background:#f0f8ff; padding:1rem 1.2rem; border-radius:10px;
               border-left:5px solid #1f4e79; margin-bottom:.5rem;}
  .user-msg   {background:#e3f2fd; padding:.8rem 1rem; border-radius:8px;
               border-left:4px solid #2196f3; margin:.4rem 0;}
  .ai-msg     {background:#f3e5f5; padding:.8rem 1rem; border-radius:8px;
               border-left:4px solid #9c27b0; margin:.4rem 0;}
</style>
""", unsafe_allow_html=True)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("sales_data.csv")
    df["Date"]       = pd.to_datetime(df["Date"])
    df["Year"]       = df["Date"].dt.year
    df["Month"]      = df["Date"].dt.month
    df["Quarter"]    = df["Date"].dt.quarter
    df["Month_Name"] = df["Date"].dt.strftime("%B")
    df["Year_Month"] = df["Date"].dt.to_period("M").astype(str)
    bins   = [17, 25, 35, 45, 55, 70]
    labels = ["18-25", "26-35", "36-45", "46-55", "56-69"]
    df["Age_Group"] = pd.cut(df["Customer_Age"], bins=bins, labels=labels)
    return df

# ── RAG system (cached so it loads once per session) ─────────────────────────
@st.cache_resource
def build_rag_system(api_key: str, df: pd.DataFrame):
    os.environ["OPENAI_API_KEY"] = api_key

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import HumanMessage, AIMessage
    from langchain_core.documents import Document

    # ── Aggregations ──────────────────────────────────────────────────────────
    total_sales   = df["Sales"].sum()
    avg_sales     = df["Sales"].mean()
    median_sales  = df["Sales"].median()
    std_sales     = df["Sales"].std()
    avg_sat       = df["Customer_Satisfaction"].mean()

    product_stats = df.groupby("Product").agg(
        Total_Sales=("Sales","sum"), Avg_Sales=("Sales","mean"),
        Median_Sales=("Sales","median"), Transactions=("Sales","count"),
        Avg_Satisfaction=("Customer_Satisfaction","mean")).round(2)
    product_stats["Revenue_Share"] = (product_stats["Total_Sales"]/total_sales*100).round(2)

    region_stats = df.groupby("Region").agg(
        Total_Sales=("Sales","sum"), Avg_Sales=("Sales","mean"),
        Median_Sales=("Sales","median"), Transactions=("Sales","count"),
        Avg_Satisfaction=("Customer_Satisfaction","mean")).round(2)
    region_stats["Revenue_Share"] = (region_stats["Total_Sales"]/total_sales*100).round(2)

    age_stats = df.groupby("Age_Group", observed=True).agg(
        Total_Sales=("Sales","sum"), Avg_Sales=("Sales","mean"),
        Transactions=("Sales","count"),
        Avg_Satisfaction=("Customer_Satisfaction","mean")).round(2)
    age_stats["Revenue_Share"] = (age_stats["Total_Sales"]/total_sales*100).round(2)

    gender_stats = df.groupby("Customer_Gender").agg(
        Total_Sales=("Sales","sum"), Avg_Sales=("Sales","mean"),
        Transactions=("Sales","count")).round(2)
    gender_stats["Revenue_Share"] = (gender_stats["Total_Sales"]/total_sales*100).round(2)

    yearly_stats = df.groupby("Year").agg(
        Total_Sales=("Sales","sum"), Transactions=("Sales","count"),
        Avg_Satisfaction=("Customer_Satisfaction","mean")).round(2)

    quarterly_stats = df.groupby(["Year","Quarter"]).agg(
        Total_Sales=("Sales","sum"), Transactions=("Sales","count")).round(2).reset_index()

    monthly_stats = df.groupby("Year_Month").agg(
        Total_Sales=("Sales","sum"), Transactions=("Sales","count")).round(2).reset_index().sort_values("Year_Month")

    top_product    = product_stats["Total_Sales"].idxmax()
    bottom_product = product_stats["Total_Sales"].idxmin()
    top_region     = region_stats["Total_Sales"].idxmax()
    bottom_region  = region_stats["Total_Sales"].idxmin()
    best_month     = monthly_stats.loc[monthly_stats["Total_Sales"].idxmax(), "Year_Month"]
    worst_month    = monthly_stats.loc[monthly_stats["Total_Sales"].idxmin(), "Year_Month"]

    # ── Build stat documents ──────────────────────────────────────────────────
    docs = []

    doc1 = f"""
OVERALL BUSINESS SUMMARY:
- Total Sales Revenue     : ${total_sales:,.2f}
- Total Transactions      : {len(df):,}
- Average Sales per Trans : ${avg_sales:,.2f}
- Median Sales per Trans  : ${median_sales:,.2f}
- Std Deviation of Sales  : ${std_sales:,.2f}
- Min / Max Sales         : ${df['Sales'].min():,} / ${df['Sales'].max():,}
- Average Customer Sat    : {avg_sat:.2f} / 5.0
- Date Range              : {df['Date'].min().date()} to {df['Date'].max().date()}
"""
    docs.append(Document(page_content=doc1, metadata={"category":"overall"}))

    doc2 = "PRODUCT PERFORMANCE ANALYSIS:\n"
    for prod, row in product_stats.iterrows():
        doc2 += (f"\n{prod}: Total ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%), "
                 f"Avg ${row['Avg_Sales']:,.2f}, Median ${row['Median_Sales']:,.2f}, "
                 f"Transactions {int(row['Transactions']):,}, Satisfaction {row['Avg_Satisfaction']:.2f}/5\n")
    docs.append(Document(page_content=doc2, metadata={"category":"product"}))

    doc3 = "REGIONAL SALES ANALYSIS:\n"
    for region, row in region_stats.iterrows():
        doc3 += (f"\n{region}: Total ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%), "
                 f"Avg ${row['Avg_Sales']:,.2f}, Satisfaction {row['Avg_Satisfaction']:.2f}/5\n")
    docs.append(Document(page_content=doc3, metadata={"category":"regional"}))

    doc4 = "SALES BY TIME PERIOD:\nYearly:\n"
    for yr, row in yearly_stats.iterrows():
        doc4 += f"  {yr}: ${row['Total_Sales']:,.2f}  ({int(row['Transactions'])} tx, sat {row['Avg_Satisfaction']:.2f})\n"
    doc4 += "Monthly:\n"
    for _, row in monthly_stats.iterrows():
        doc4 += f"  {row['Year_Month']}: ${row['Total_Sales']:,.2f}\n"
    docs.append(Document(page_content=doc4, metadata={"category":"temporal"}))

    doc5 = "CUSTOMER DEMOGRAPHICS:\nBy Age Group:\n"
    for age, row in age_stats.iterrows():
        doc5 += f"  {age}: ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%), sat {row['Avg_Satisfaction']:.2f}\n"
    doc5 += "By Gender:\n"
    for gender, row in gender_stats.iterrows():
        doc5 += f"  {gender}: ${row['Total_Sales']:,.2f} ({row['Revenue_Share']}%)\n"
    docs.append(Document(page_content=doc5, metadata={"category":"demographics"}))

    cross = df.groupby(["Product","Region"]).agg(Total_Sales=("Sales","sum"),Avg_Sales=("Sales","mean")).round(2).reset_index()
    doc6 = "PRODUCT × REGION CROSS-ANALYSIS:\n"
    for _, row in cross.iterrows():
        doc6 += f"  {row['Product']} in {row['Region']}: ${row['Total_Sales']:,.2f} (avg ${row['Avg_Sales']:,.2f})\n"
    docs.append(Document(page_content=doc6, metadata={"category":"cross-analysis"}))

    doc7 = f"""
KEY INSIGHTS:
- Top product    : {top_product} (${product_stats.loc[top_product,'Total_Sales']:,.2f})
- Bottom product : {bottom_product} (${product_stats.loc[bottom_product,'Total_Sales']:,.2f})
- Top region     : {top_region} (${region_stats.loc[top_region,'Total_Sales']:,.2f})
- Bottom region  : {bottom_region} (${region_stats.loc[bottom_region,'Total_Sales']:,.2f})
- Best month     : {best_month}
- Worst month    : {worst_month}
- Overall avg sat: {avg_sat:.2f}/5.0
"""
    docs.append(Document(page_content=doc7, metadata={"category":"insights"}))

    # ── Load PDF domain documents (with progress) ─────────────────────────────
    splitter  = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    pdf_docs  = []
    pdf_files = sorted(glob.glob("*.pdf"))
    if pdf_files:
        pdf_bar = st.progress(0, text="Loading PDF knowledge base…")
        for idx, pdf_path in enumerate(pdf_files):
            try:
                loader = PyPDFLoader(pdf_path)
                chunks = splitter.split_documents(loader.load())
                for c in chunks:
                    c.metadata["source_type"] = "pdf"
                pdf_docs.extend(chunks)
            except Exception:
                pass
            pdf_bar.progress((idx + 1) / len(pdf_files),
                             text=f"Loaded {idx+1}/{len(pdf_files)} PDFs…")
        pdf_bar.empty()

    all_docs = docs + pdf_docs

    # ── Vector store ───────────────────────────────────────────────────────────
    emb_msg = st.info(f"⚙️ Generating embeddings for {len(all_docs)} documents… (30–60 sec)")
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(
        documents=all_docs,
        embedding=embeddings,
    )
    emb_msg.empty()
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # ── Prompt (LCEL with memory placeholder) ────────────────────────────────
    SYSTEM_TEMPLATE = """You are InsightForge, an expert AI-powered Business Intelligence Assistant.
Use the retrieved business data context to answer accurately and insightfully.

{context}

Guidelines:
- Cite specific numbers, percentages, and rankings from the data.
- Highlight trends, patterns, and anomalies where relevant.
- Offer concise, actionable recommendations.
- Use professional business language with structured formatting.
"""
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # ── LCEL Chain ────────────────────────────────────────────────────────────
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    llm = ChatOpenAI(model="gpt-4o", temperature=0.1, max_tokens=1500)
    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["question"]))
        )
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    return chain, product_stats, region_stats, age_stats, gender_stats, monthly_stats, quarterly_stats


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 InsightForge")
    st.markdown("*AI-Powered Business Intelligence*")
    st.divider()

    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-…")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🤖 AI Assistant", "📈 Visualizations", "🔍 Data Explorer"],
    )
    st.divider()
    st.caption("InsightForge — Capstone Project")

# ── Load data always ──────────────────────────────────────────────────────────
df = load_data()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown('<p class="big-title">📊 InsightForge Business Intelligence</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">AI-powered analytics powered by GPT-4o · LangChain · FAISS</p>', unsafe_allow_html=True)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Revenue", f"${df['Sales'].sum():,.0f}")
    with col2:
        st.metric("Transactions", f"{len(df):,}")
    with col3:
        st.metric("Avg Sale", f"${df['Sales'].mean():,.2f}")
    with col4:
        st.metric("Avg Satisfaction", f"{df['Customer_Satisfaction'].mean():.2f} / 5.0")

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Revenue by Product")
        prod = df.groupby("Product")["Sales"].sum().reset_index().sort_values("Sales")
        fig = px.bar(prod, x="Sales", y="Product", orientation="h",
                     template="plotly_white", color="Sales", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=0,r=0,t=20,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Revenue by Region")
        reg = df.groupby("Region")["Sales"].sum().reset_index()
        fig = px.pie(reg, names="Region", values="Sales", hole=0.38,
                     template="plotly_white", color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(margin=dict(l=0,r=0,t=20,b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Sales Trend")
    monthly = df.groupby("Year_Month")["Sales"].sum().reset_index().sort_values("Year_Month")
    monthly["Date"] = pd.to_datetime(monthly["Year_Month"])
    fig = px.line(monthly, x="Date", y="Sales", template="plotly_white", markers=True)
    fig.update_traces(line_color="steelblue")
    fig.update_layout(margin=dict(l=0,r=0,t=20,b=0))
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AI ASSISTANT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Assistant":
    st.markdown('<p class="big-title">🤖 AI Business Intelligence Assistant</p>', unsafe_allow_html=True)
    st.markdown("Ask any business question — InsightForge answers using your sales data + domain research.")

    if not api_key:
        st.warning("Please enter your OpenAI API key in the sidebar to activate the assistant.")
        st.stop()

    with st.spinner("Loading InsightForge AI system…"):
        try:
            chain, *_ = build_rag_system(api_key, df)
        except Exception as e:
            st.error(f"Failed to initialise the AI system: {e}")
            st.stop()

    st.success("InsightForge is ready! Ask your business question below.")

    # Session chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Suggested questions
    st.subheader("Suggested Questions")
    suggestions = [
        "Which product generates the highest revenue?",
        "How do the regions compare in sales performance?",
        "What are the customer satisfaction trends by age group?",
        "Which month had the best and worst sales?",
        "What strategic recommendations do you suggest to improve revenue?",
    ]
    cols = st.columns(len(suggestions))
    for col, q in zip(cols, suggestions):
        if col.button(q, use_container_width=True):
            st.session_state["prefill"] = q

    st.divider()

    # Chat input
    user_q = st.chat_input("Ask InsightForge…")
    if "prefill" in st.session_state:
        user_q = st.session_state.pop("prefill")

    if user_q:
        # Build langchain message history from session state
        lc_history = []
        for role, msg in st.session_state.chat_history:
            if role == "user":
                lc_history.append(HumanMessage(content=msg))
            else:
                lc_history.append(AIMessage(content=msg))
        with st.spinner("Analysing…"):
            response = chain.invoke({"question": user_q, "chat_history": lc_history})
        st.session_state.chat_history.append(("user", user_q))
        st.session_state.chat_history.append(("ai", response))

    # Render conversation
    for role, msg in st.session_state.chat_history:
        if role == "user":
            st.markdown(f'<div class="user-msg">🧑 **You:** {msg}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-msg">🤖 **InsightForge:** {msg}</div>', unsafe_allow_html=True)

    if st.session_state.chat_history:
        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Visualizations":
    st.markdown('<p class="big-title">📈 Data Visualizations</p>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Sales Trends", "Products", "Regions", "Demographics", "Heatmap", "Quarterly"
    ])

    with tab1:
        monthly = df.groupby("Year_Month")["Sales"].sum().reset_index().sort_values("Year_Month")
        monthly["Date"] = pd.to_datetime(monthly["Year_Month"])
        fig = px.line(monthly, x="Date", y="Sales", title="Monthly Sales Revenue Trend",
                      markers=True, template="plotly_white")
        fig.update_traces(line_color="steelblue")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        prod = df.groupby("Product").agg(
            Total_Sales=("Sales","sum"), Avg_Satisfaction=("Customer_Satisfaction","mean")
        ).round(2).reset_index().sort_values("Total_Sales", ascending=True)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Total Sales by Product", "Avg Satisfaction"))
        fig.add_trace(go.Bar(y=prod["Product"], x=prod["Total_Sales"], orientation="h",
                             marker_color="steelblue", name="Sales"), row=1, col=1)
        fig.add_trace(go.Bar(y=prod["Product"], x=prod["Avg_Satisfaction"], orientation="h",
                             marker_color="coral", name="Satisfaction"), row=1, col=2)
        fig.update_layout(title="Product Category Analysis", template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        reg = df.groupby("Region").agg(
            Total_Sales=("Sales","sum"), Avg_Satisfaction=("Customer_Satisfaction","mean")
        ).round(2).reset_index()
        fig = make_subplots(rows=1, cols=2,
                            specs=[[{"type":"pie"}, {"type":"bar"}]],
                            subplot_titles=("Revenue Share", "Avg Satisfaction"))
        fig.add_trace(go.Pie(labels=reg["Region"], values=reg["Total_Sales"],
                             hole=0.35, marker_colors=px.colors.qualitative.Set2), row=1, col=1)
        fig.add_trace(go.Bar(x=reg["Region"], y=reg["Avg_Satisfaction"],
                             marker_color=px.colors.qualitative.Set2), row=1, col=2)
        fig.update_layout(title="Regional Analysis", template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        age = df.groupby("Age_Group", observed=True)["Sales"].sum().reset_index()
        gen = df.groupby("Customer_Gender")["Sales"].sum().reset_index()
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Sales by Age Group", "Sales by Gender"))
        fig.add_trace(go.Bar(x=age["Age_Group"].astype(str), y=age["Sales"],
                             marker_color="mediumseagreen"), row=1, col=1)
        fig.add_trace(go.Bar(x=gen["Customer_Gender"], y=gen["Sales"],
                             marker_color=["mediumpurple","tomato"]), row=1, col=2)
        fig.update_layout(title="Customer Demographics", template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        hm = df.pivot_table(values="Sales", index="Product", columns="Region", aggfunc="sum")
        fig = px.imshow(hm, title="Revenue Heatmap: Product vs Region",
                        labels=dict(color="Sales ($)"), template="plotly_white",
                        color_continuous_scale="Blues", text_auto=".2s")
        st.plotly_chart(fig, use_container_width=True)

    with tab6:
        qtr = df.groupby(["Year","Quarter"])["Sales"].sum().reset_index()
        qtr["Q"] = "Q" + qtr["Quarter"].astype(str)
        fig = px.bar(qtr, x="Q", y="Sales", color=qtr["Year"].astype(str),
                     barmode="group", title="Quarterly Sales by Year",
                     template="plotly_white",
                     labels={"Sales":"Total Sales ($)", "Q":"Quarter"})
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Data Explorer":
    st.markdown('<p class="big-title">🔍 Data Explorer</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        products = st.multiselect("Product", df["Product"].unique(), default=list(df["Product"].unique()))
    with col2:
        regions  = st.multiselect("Region",  df["Region"].unique(),  default=list(df["Region"].unique()))
    with col3:
        genders  = st.multiselect("Gender",  df["Customer_Gender"].unique(), default=list(df["Customer_Gender"].unique()))

    filtered = df[
        df["Product"].isin(products) &
        df["Region"].isin(regions) &
        df["Customer_Gender"].isin(genders)
    ]

    st.markdown(f"**{len(filtered):,} records** match your filters.")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Sales",   f"${filtered['Sales'].sum():,.0f}")
    col_b.metric("Avg Sale",      f"${filtered['Sales'].mean():,.2f}")
    col_c.metric("Avg Sat Score", f"{filtered['Customer_Satisfaction'].mean():.2f}")

    st.divider()
    st.dataframe(
        filtered.sort_values("Date", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=400,
    )

    csv = filtered.to_csv(index=False).encode()
    st.download_button("Download filtered CSV", csv, "insightforge_filtered.csv", "text/csv")
