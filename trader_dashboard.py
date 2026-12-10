import os
import subprocess
import sys
import streamlit as st

# आपकी ट्रेडिंग फाइलों का पक्का रास्ता
BASE_DIR = r"C:\Users\HP\Desktop\Day Trader\day-trader-skills-all"

st.set_page_config(page_title="Day Trader Dashboard", layout="wide")
st.title("📈 Day Trader Skill — Local Web Dashboard")

def run_tool(script_rel_path, args):
    script_full_path = os.path.join(BASE_DIR, script_rel_path)
    with st.spinner("डेटा लोड हो रहा है... कृपया प्रतीक्षा करें..."):
        result = subprocess.run(
            [sys.executable, script_full_path] + args,
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )
        if result.stdout:
            st.success("डेटा मिल गया:")
            st.code(result.stdout, language="text")
        if result.stderr:
            st.error("एरर आया:")
            st.code(result.stderr, language="text")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. स्टॉक चुनें")
    ticker = st.text_input("US Stock Ticker (जैसे TSLA, NVDA, AAPL)", value="TSLA").upper()
    hours = st.slider("कितने घंटे पुरानी खबरें देखें?", 1, 48, 12)

with col2:
    st.subheader("2. टूल चलाएं")
    b1, b2, b3 = st.columns(3)
    
    if b1.button("📰 ताज़ा खबरें (News)"):
        run_tool(r"trader-news\trader-news\news.py", ["--tickers", ticker, "--hours", str(hours)])
        
    if b2.button("📊 कंपनी के नतीजे (Facts)"):
        run_tool(r"trader-analyst\trader-analyst\facts.py", [ticker])
        
    if b3.button("🎯 एंट्री चेक (ORB Setup)"):
        run_tool(r"trader-entry\trader-entry\entry.py", ["check", ticker, "--setup", "orb"])

st.divider()
st.subheader("3. मार्केट-वाइड टूल्स")
m1, m2, m3 = st.columns(3)

if m1.button("🔍 आज के ब्रेकआउट स्कैन करें (10:15 ORB)"):
    run_tool(r"trader-scanner\trader-scanner\scan.py", ["orb", "--at", "10:15"])

if m2.button("📅 प्री-मार्केट स्कैन (Daily)"):
    run_tool(r"trader-scanner\trader-scanner\scan.py", ["daily"])

if m3.button("🏛️ पेलोसी ट्रेड ट्रैकर (Congress)"):
    run_tool(r"trader-pelosi\trader-pelosi\ptr.py", ["index", "--member", "pelosi"])
