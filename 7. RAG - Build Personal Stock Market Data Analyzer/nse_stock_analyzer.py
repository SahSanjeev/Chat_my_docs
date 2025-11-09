import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta
from langchain_ollama import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
import os

# Page configuration
st.set_page_config(
    page_title="📈 NSE Stock Analyzer",
    page_icon="🇮🇳",
    layout="wide"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Initialize models
@st.cache_resource
def load_models():
    return {
        'llm': ChatOllama(
            model="llama3.2:1b",
            base_url="http://localhost:11434",
            temperature=0.2
        ),
        'embeddings': OllamaEmbeddings(model="llama3.2:1b")
    }

# Get NSE stock data with .NS suffix
def get_nse_stock_data(ticker, period="1y"):
    # Add .NS suffix for NSE stocks if not present
    if not ticker.endswith('.NS'):
        ticker += '.NS'
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    return hist, ticker

# Technical analysis functions (same as before)
def calculate_rsi(data, window=14):
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data, short_window=12, long_window=26, signal_window=9):
    exp1 = data['Close'].ewm(span=short_window, adjust=False).mean()
    exp2 = data['Close'].ewm(span=long_window, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=signal_window, adjust=False).mean()
    return macd, signal

# Popular NSE stocks
NSE_STOCKS = {
    'RELIANCE': 'Reliance Industries',
    'TCS': 'Tata Consultancy Services',
    'HDFCBANK': 'HDFC Bank',
    'INFY': 'Infosys',
    'ICICIBANK': 'ICICI Bank',
    'HINDUNILVR': 'Hindustan Unilever',
    'ITC': 'ITC Limited',
    'SBIN': 'State Bank of India',
    'BHARTIARTL': 'Bharti Airtel',
    'KOTAKBANK': 'Kotak Mahindra Bank'
}

# UI Components
st.title("🇮🇳 NSE Stock Market Analyzer")

# Sidebar for stock selection
with st.sidebar:
    st.header("NSE Stock Selection")
    
    # Stock selection with search
    selected_stock = st.selectbox(
        "Select a stock:",
        options=list(NSE_STOCKS.keys()),
        format_func=lambda x: f"{x} - {NSE_STOCKS[x]}"
    )
    
    # Custom ticker input
    custom_ticker = st.text_input("Or enter NSE ticker (e.g., TATAMOTORS):", "").upper()
    
    # Use custom ticker if provided, otherwise use selected stock
    ticker = custom_ticker if custom_ticker else selected_stock
    
    period = st.selectbox(
        "Time Period:",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"],
        index=3
    )
    
    st.markdown("---")
    st.header("Analysis Options")
    show_rsi = st.checkbox("Show RSI", value=True)
    show_macd = st.checkbox("Show MACD", value=True)
    show_volume = st.checkbox("Show Volume", value=True)

# Main content
try:
    # Get stock data
    data, full_ticker = get_nse_stock_data(ticker, period)
    
    if data.empty:
        st.warning("No data found for the selected NSE stock. Make sure the ticker is correct.")
    else:
        # Remove timezone from index for plotting
        data.index = data.index.tz_localize(None)
        
        # Calculate indicators
        data['RSI'] = calculate_rsi(data)
        data['MACD'], data['Signal'] = calculate_macd(data)
        
        # Create main chart (Candlestick)
        fig = go.Figure()
        
        # Candlesticks
        fig.add_trace(go.Candlestick(
            x=data.index,
            open=data['Open'],
            high=data['High'],
            low=data['Low'],
            close=data['Close'],
            name='Price'
        ))
        
        # Add volume if selected
        if show_volume:
            fig.add_trace(go.Bar(
                x=data.index,
                y=data['Volume'],
                name='Volume',
                yaxis='y2',
                marker_color='rgba(100, 100, 255, 0.5)'
            ))
        
        # Update layout
        fig.update_layout(
            title=f"{ticker} ({NSE_STOCKS.get(ticker, 'NSE Stock')}) - {period} Analysis",
            xaxis_title="Date",
            yaxis_title="Price (₹)",
            template="plotly_white",
            height=600,
            showlegend=True,
            yaxis2=dict(
                title="Volume",
                overlaying="y",
                side="right",
                showgrid=False
            ) if show_volume else None
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Add RSI chart
        if show_rsi:
            st.subheader("Relative Strength Index (RSI)")
            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['RSI'],
                name='RSI'
            ))
            rsi_fig.add_hline(y=70, line_dash="dash", line_color="red", name="Overbought (70)")
            rsi_fig.add_hline(y=30, line_dash="dash", line_color="green", name="Oversold (30)")
            rsi_fig.update_layout(height=300)
            st.plotly_chart(rsi_fig, use_container_width=True)
        
        # Add MACD chart
        if show_macd:
            st.subheader("Moving Average Convergence Divergence (MACD)")
            macd_fig = go.Figure()
            macd_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['MACD'],
                name='MACD',
                line=dict(color='blue', width=2)
            ))
            macd_fig.add_trace(go.Scatter(
                x=data.index,
                y=data['Signal'],
                name='Signal',
                line=dict(color='red', width=1)
            ))
            macd_fig.update_layout(height=300)
            st.plotly_chart(macd_fig, use_container_width=True)
            
        # Add AI Analysis
        st.markdown("---")
        st.subheader("📊 AI-Powered Analysis")
        
        # Load models
        models = load_models()
        
        # Get recent price action
        recent_data = data.tail(5)
        price_summary = f"""
        Recent Price Action for {ticker} ({NSE_STOCKS.get(ticker, 'NSE Stock')}):
        - Current Price: ₹{data['Close'].iloc[-1]:.2f}
        - 5-day Change: {((data['Close'].iloc[-1] / data['Close'].iloc[-5]) - 1) * 100:.2f}%
        - 20-day MA: ₹{data['Close'].rolling(window=20).mean().iloc[-1]:.2f}
        - 50-day MA: ₹{data['Close'].rolling(window=50).mean().iloc[-1]:.2f}
        - RSI: {data['RSI'].iloc[-1]:.2f}
        """
        
        # Chat interface
        user_question = st.text_area(
            "Ask a question about this stock:",
            placeholder=f"E.g., What does the current RSI indicate about {ticker}?",
            height=100
        )
        
        if st.button("Analyze"):
            with st.spinner("Analyzing market data..."):
                try:
                    # Create prompt with financial context
                    prompt = f"""You are a professional stock market analyst specializing in Indian markets. 
                    Analyze the following NSE stock data and provide insights:
                    
                    {price_summary}
                    
                    Question: {user_question}
                    
                    Provide a detailed analysis with potential trading considerations:"""
                    
                    # Get AI response
                    response = models['llm'].invoke(prompt)
                    
                    # Update chat history
                    st.session_state.chat_history.append({
                        "question": user_question,
                        "answer": response.content
                    })
                    
                    # Display response
                    st.markdown("### 📈 Analysis")
                    st.write(response.content)
                    
                except Exception as e:
                    st.error(f"Error generating analysis: {str(e)}")
            
            # Display chat history
            if st.session_state.chat_history:
                st.markdown("---")
                st.subheader("💬 Analysis History")
                for chat in reversed(st.session_state.chat_history):
                    with st.expander(f"Q: {chat['question']}"):
                        st.write(chat['answer'])
            
except Exception as e:
    st.error(f"Error fetching data: {str(e)}")
    st.info("Please check the NSE stock ticker and try again. Make sure to use the correct NSE ticker (e.g., RELIANCE, TCS, INFY).")

# Add some styling
st.markdown("""
    <style>
    .stTextArea [data-baseweb="textarea"] {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stAlert {
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)
