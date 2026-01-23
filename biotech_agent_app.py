import streamlit as st
import pandas as pd
from fredapi import Fred
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain import hub

# --- 1. SETUP ---
st.set_page_config(page_title="Biotech Strategy Agent", layout="wide")
st.title("🧪 Commercial Strategy & Macro-Risk Agent")

# Initialize FRED
fred = Fred(api_key=st.secrets["FRED_API_KEY"])

# Define a tool for the AI to get economic context
def get_healthcare_index(query):
    # 'CPIMEDSL' is the FRED code for Medical Care CPI
    data = fred.get_series('CPIMEDSL')
    return f"The latest Consumer Price Index for Medical Care is {data.iloc[-1]}. Recent trend: {data.tail(3).to_string()}"

tools = [
    Tool(
        name="HealthcareEconomicMonitor",
        func=get_healthcare_index,
        description="Use this to get the latest macro-economic trends for healthcare and medical costs."
    )
]

# --- 2. THE BRAIN (LLM & AGENT) ---
llm = ChatOpenAI(model="gpt-4o", temperature=0, api_key=st.secrets["OPENAI_API_KEY"])

# Professional Director-level prompt
base_prompt = hub.pull("hwchase17/react") 
system_msg = """You are a Strategic Director of Biotech Analytics. 
Your goal is to provide high-level commercial launch readiness advice.
When a user asks about a ticker or drug, first check the HealthcareEconomicMonitor for macro trends.
Then, synthesize that with your internal knowledge of the biotech sector to provide:
1. A 'Launch Readiness' score (1-10).
2. Impact of macro-economic shifts (e.g., inflation/rates) on this sector.
3. A strategic recommendation for the Oakland/Bay Area market."""

# --- 3. THE UI ---
with st.sidebar:
    st.header("Control Panel")
    ticker = st.text_input("Biotech Ticker", "GILD")
    market = st.selectbox("Target Market", ["Oakland/East Bay", "South San Francisco", "Global"])

if st.button("Generate Strategy Memo"):
    # Initialize Agent
    agent = create_react_agent(llm, tools, base_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    with st.spinner("Agent is reasoning through market data..."):
        response = agent_executor.invoke({
            "input": f"Analyze the commercial launch landscape for {ticker} in the {market} market. {system_msg}"
        })
        
        st.subheader("📊 Director's Strategic Memo")
        st.markdown(response["output"])
