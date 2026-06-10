import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from datetime import datetime

# Page configurations
st.set_page_config(
    page_title="FinShield Network - Fraud Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark custom styling
st.markdown("""
<style>
    .stApp {
        background-color: #04060b;
        color: #ffffff;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 800;
        color: #13d4c7;
    }
    div[data-testid="stMetricLabel"] {
        color: #8b92b6;
        letter-spacing: 1px;
    }
    .stButton>button {
        background: linear-gradient(135deg, #bce211 0%, #13d4c7 100%);
        color: #030408 !important;
        font-weight: 700;
        border: none;
        border-radius: 10px;
    }
    .report-card {
        background-color: rgba(16, 20, 38, 0.45);
        border: 1px solid rgba(19, 212, 199, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        font-family: monospace;
    }
</style>
""", unsafe_allow_value_tracker=True, unsafe_allow_html=True)

# Cache data loading
@st.cache_data
def load_processed_data():
    file_path = Path(__file__).parent.parent.parent / "data/processed/processed_transactions.csv"
    if file_path.exists():
        df = pd.read_csv(file_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    return None

df = load_processed_data()

# Navigation
st.sidebar.title("🛡️ FinShield Network")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "NAVIGATION CONSOLE",
    ["Overview Analytics", "Fraud Risk Meter", "Behavior Profile", "Fraud Network Graph"]
)

# FastAPI URL
API_URL = "http://localhost:8000"

# PAGE 1: OVERVIEW
if page == "Overview Analytics":
    st.title("🛡️ Fraud Intelligence Overview")
    st.markdown("Real-time telemetry and business fraud classification summaries.")
    st.markdown("---")
    
    if df is not None:
        # Query the backend dataset-explorer to get exact metrics
        ds_stats = None
        try:
            res = requests.get(f"{API_URL}/dataset-explorer")
            if res.status_code == 200:
                ds_stats = res.json()
        except Exception:
            pass
            
        if ds_stats:
            total_tx = ds_stats["total_records"]
            fraud_tx = ds_stats["fraud_records"]
            clean_tx = ds_stats["clean_records"]
            features_count = ds_stats["features_dim"]
            split_str = f"{ds_stats['split_train']} / {ds_stats['split_val']} / {ds_stats['split_test']}"
        else:
            total_tx = len(df)
            fraud_tx = df["is_fraud"].sum()
            clean_tx = total_tx - fraud_tx
            exclude = ["transaction_id", "timestamp", "city", "country", "is_fraud"]
            features_count = len([c for c in df.columns if c not in exclude])
            train_count = int(total_tx * 0.8)
            val_count = int(total_tx * 0.1)
            test_count = total_tx - train_count - val_count
            split_str = f"{train_count} / {val_count} / {test_count}"

        # Key metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("TOTAL TRANSACTIONS", f"{total_tx:,}")
        with col2:
            st.metric("FRAUD CASES", f"{fraud_tx:,}")
        with col3:
            st.metric("NON-FRAUD CASES", f"{clean_tx:,}")
        with col4:
            st.metric("NUMBER OF FEATURES", f"{features_count}")
        with col5:
            st.metric("TRAIN / VAL / TEST SPLIT", split_str)
            
        st.markdown("---")
        
        # Charts row
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.subheader("Transaction Amounts Distribution")
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor('#04060b')
            ax.set_facecolor('#070b13')
            ax.hist(df[df["is_fraud"] == 0]["amount"], bins=30, alpha=0.5, label="Legitimate", color="#13d4c7")
            ax.hist(df[df["is_fraud"] == 1]["amount"], bins=30, alpha=0.8, label="Fraudulent", color="#ff3366")
            ax.set_yscale('log')
            ax.set_xlabel("Amount ($)", color="#ffffff")
            ax.set_ylabel("Count (Log Scale)", color="#ffffff")
            ax.tick_params(colors="#8b92b6")
            ax.legend(facecolor='#04060b', edgecolor='none', labelcolor='#ffffff')
            st.pyplot(fig)
            
        with chart_col2:
            st.subheader("Transactions Velocity over Time")
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_facecolor('#04060b')
            ax.set_facecolor('#070b13')
            df_resampled = df.set_index("timestamp").resample("6H").size()
            ax.plot(df_resampled.index, df_resampled.values, color="#bce211", linewidth=2)
            ax.set_xlabel("Time", color="#ffffff")
            ax.set_ylabel("Tx Count", color="#ffffff")
            ax.tick_params(colors="#8b92b6")
            st.pyplot(fig)
            
    else:
        st.warning("Processed transactions dataset not found. Start the FastAPI server first to bootstrap the database.")

# PAGE 2: FRAUD RISK METER
elif page == "Fraud Risk Meter":
    st.title("📟 Real-Time Fraud Risk Meter")
    st.markdown("Evaluate an individual transaction to compute threat scoring bounds.")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Inference Form Parameters")
        with st.form("risk_form"):
            user_id = st.number_input("User ID", min_value=1, value=1002)
            merchant_id = st.number_input("Merchant ID", min_value=1, value=5003)
            amount = st.number_input("Transaction Amount ($)", min_value=0.01, value=45.90)
            city = st.selectbox("City Location", ["Delhi", "London", "New York", "Tokyo", "Paris", "Sydney"])
            device_id = st.text_input("Device ID", value="DEV_102")
            ip_address = st.text_input("IP Address", value="192.168.1.15")
            
            submit = st.form_submit_button("COMPUTE RISK INDEX")
            
    with col2:
        st.subheader("Threat Score Diagnosis")
        if submit:
            payload = {
                "user_id": int(user_id),
                "merchant_id": int(merchant_id),
                "amount": float(amount),
                "city": city,
                "country": "UNKNOWN", # backend maps coordinates from city
                "device_id": device_id,
                "browser": "Chrome",
                "ip_address": ip_address,
                "transaction_type": "purchase",
                "timestamp": datetime.now().isoformat()
            }
            
            try:
                res = requests.post(f"{API_URL}/predict", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    
                    # Score gauge representation
                    score = data["risk_score"]
                    level = data["risk_level"]
                    
                    st.markdown(f"### Score: `{score}/100`")
                    if level == "HIGH":
                        st.error(f"RISK LEVEL: {level} (Blocked)")
                    elif level == "MEDIUM":
                        st.warning(f"RISK LEVEL: {level} (Review)")
                    else:
                        st.success(f"RISK LEVEL: {level} (Approved)")
                        
                    st.markdown("---")
                    st.subheader("Model Risk Attributions (SHAP)")
                    for feat, val, pct in data["shap_explanation"]:
                        st.progress(int(pct), text=f"{feat.replace('_', ' ').title()}: +{pct:.1f}%")
                        
                else:
                    st.error(f"FastAPI Server returned code {res.status_code}")
            except Exception as e:
                st.error(f"Could not connect to FastAPI server at {API_URL}: {e}")
        else:
            st.info("Fill parameters in the form and click Compute to score the transaction threat level.")

# PAGE 3: BEHAVIOR ANALYTICS
elif page == "Behavior Profile":
    st.title("👤 User Behavior Profiling")
    st.markdown("Audit user profiles and flag anomalous spend multipliers or unrecognized device footprints.")
    st.markdown("---")
    
    user_id = st.number_input("Enter User Account ID", min_value=1000, value=1002)
    
    if st.button("RETRIEVE PROFILE STATUS"):
        payload = {
            "user_id": int(user_id),
            "merchant_id": 5001,
            "amount": 100.0,
            "city": "London",
            "country": "UNKNOWN",
            "device_id": "DEV_102",
            "browser": "Chrome",
            "ip_address": "192.168.1.1",
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            res = requests.post(f"{API_URL}/behavior-analysis", json=payload)
            if res.status_code == 200:
                data = res.json()
                st.markdown("### Profile Scan Result")
                if data["behavior_anomaly"]:
                    st.warning("⚠️ BEHAVIOR ANOMALY DETECTED")
                else:
                    st.success("🟢 COMPLIANT PROFILE")
                st.info(data["reason"])
            else:
                st.error(f"Error fetching profile details: {res.status_code}")
        except Exception as e:
            st.error(f"Failed to connect to FastAPI server: {e}")

# PAGE 4: FRAUD NETWORK GRAPH
elif page == "Fraud Network Graph":
    st.title("🕸️ Graph Fraud Network Explorer")
    st.markdown("Visualizing multi-entity connections linking users, devices, and merchants.")
    st.markdown("---")
    
    if df is not None:
        st.subheader("Local User-Merchant-Device Graph Topology")
        
        # Build a small visual subset graph using networkx
        subset_df = df.head(50)
        G = nx.Graph()
        
        for idx, row in subset_df.iterrows():
            u = f"USR_{row['user_id']}"
            m = f"MER_{row['merchant_id']}"
            d = f"DEV_{row['device_id']}"
            G.add_edge(u, m, color="#13d4c7")
            G.add_edge(u, d, color="#bce211")
            
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#04060b')
        ax.set_facecolor('#070b13')
        
        pos = nx.spring_layout(G)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=120, node_color="#13d4c7", alpha=0.9)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="rgba(255,255,255,0.08)", width=1.0)
        
        # Draw labels for top 15 nodes to keep clean
        labels = {node: node for i, node in enumerate(G.nodes()) if i < 15}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_color="#ffffff", ax=ax)
        
        plt.axis('off')
        st.pyplot(fig)
        
        st.info("This graph represents the interactive client topology. Suspected shared devices are represented by dense clusters linking multiple distinct user nodes.")
    else:
        st.warning("No transaction logs available to render Graph structures.")


