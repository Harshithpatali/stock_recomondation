import yfinance as yf
import streamlit as st
import pandas as pd
import numpy as np
import ta  # Technical analysis library
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from datetime import datetime, timedelta

# App title and configuration
st.set_page_config(page_title="Stock Recommendation Engine", layout="wide")
st.title("📈 Stock Recommendation Engine")
st.markdown("""
This app predicts whether you should **hold** or **sell** a stock based on machine learning analysis.
""")

# Sidebar for user input
st.sidebar.header("User Input")
symbol = st.sidebar.text_input("Enter stock symbol (e.g., RELIANCE.NS):", "RELIANCE.NS")
start_date = st.sidebar.date_input("Start date:", datetime.now() - timedelta(days=5*365))
end_date = st.sidebar.date_input("End date:", datetime.now())

# Function to get stock data
@st.cache_data
def get_stock_data(symbol, start, end):
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(start=start, end=end)
        if hist.empty:
            st.error("No data found for this symbol. Please check the symbol and try again.")
            return None
        return hist
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None

# Function to calculate technical indicators
def calculate_indicators(df):
    # Simple Moving Averages
    df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['SMA_200'] = ta.trend.sma_indicator(df['Close'], window=200)
    
    # RSI
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    
    # MACD
    macd = ta.trend.MACD(df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(df['Close'])
    df['BB_Upper'] = bollinger.bollinger_hband()
    df['BB_Lower'] = bollinger.bollinger_lband()
    
    return df.dropna()

# Function to prepare features and target
def prepare_data(df):
    # Create target (1 if price increases in next 5 days, else 0)
    df['Target'] = np.where(df['Close'].shift(-5) > df['Close'], 1, 0)
    
    # Select features
    features = df[['SMA_50', 'SMA_200', 'RSI', 'MACD', 'MACD_Diff', 'BB_Upper', 'BB_Lower']]
    target = df['Target']
    
    # Remove last 5 days (no future data)
    features = features[:-5]
    target = target[:-5]
    
    return features, target

# Function to train model
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy

# Main app logic
if st.sidebar.button("Analyze Stock"):
    with st.spinner("Fetching data and analyzing..."):
        # Get data
        data = get_stock_data(symbol, start_date, end_date)
        
        if data is not None:
            # Calculate indicators
            data_with_indicators = calculate_indicators(data.copy())
            
            # Prepare data for modeling
            features, target = prepare_data(data_with_indicators.copy())
            
            if len(features) > 10:  # Ensure enough data
                # Train model
                model, accuracy = train_model(features, target)
                
                # Get latest data for prediction
                latest = data_with_indicators.iloc[-1]
                latest_features = pd.DataFrame([[
                    latest['SMA_50'], latest['SMA_200'], latest['RSI'], 
                    latest['MACD'], latest['MACD_Diff'], latest['BB_Upper'], latest['BB_Lower']
                ]], columns=features.columns)
                
                # Make prediction
                prediction = model.predict(latest_features)
                confidence = model.predict_proba(latest_features).max()
                
                # Display results
                st.subheader(f"Analysis for {symbol}")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Recommendation", "HOLD" if prediction[0] == 1 else "SELL")
                    st.metric("Confidence", f"{confidence*100:.1f}%")
                    st.metric("Model Accuracy", f"{accuracy*100:.1f}%")
                
                with col2:
                    st.write("**Key Indicators:**")
                    st.write(f"- 50-Day SMA: {latest['SMA_50']:.2f}")
                    st.write(f"- 200-Day SMA: {latest['SMA_200']:.2f}")
                    st.write(f"- RSI: {latest['RSI']:.2f} {'(Overbought)' if latest['RSI'] > 70 else '(Oversold)' if latest['RSI'] < 30 else ''}")
                    st.write(f"- MACD: {latest['MACD']:.2f}")
                
                # Price chart
                st.subheader("Price Chart with Indicators")
                fig = go.Figure()
                
                # Price
                fig.add_trace(go.Scatter(
                    x=data.index, y=data['Close'], 
                    name='Close Price', line=dict(color='blue')))
                
                # SMAs
                fig.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['SMA_50'], 
                    name='50-Day SMA', line=dict(color='orange')))
                fig.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['SMA_200'], 
                    name='200-Day SMA', line=dict(color='green')))
                
                # Bollinger Bands
                fig.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['BB_Upper'], 
                    name='Upper BB', line=dict(color='red', dash='dash')))
                fig.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['BB_Lower'], 
                    name='Lower BB', line=dict(color='green', dash='dash')))
                
                fig.update_layout(
                    xaxis_title='Date',
                    yaxis_title='Price',
                    hovermode='x unified',
                    showlegend=True,
                    height=600
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Additional indicators
                st.subheader("Technical Indicators")
                
                # RSI Chart
                fig_rsi = go.Figure()
                fig_rsi.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['RSI'], 
                    name='RSI', line=dict(color='purple')))
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
                fig_rsi.update_layout(
                    title="Relative Strength Index (RSI)",
                    height=400
                )
                
                # MACD Chart
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['MACD'], 
                    name='MACD', line=dict(color='blue')))
                fig_macd.add_trace(go.Scatter(
                    x=data.index, y=data_with_indicators['MACD_Signal'], 
                    name='Signal', line=dict(color='orange')))
                fig_macd.update_layout(
                    title="MACD",
                    height=400
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(fig_rsi, use_container_width=True)
                with col2:
                    st.plotly_chart(fig_macd, use_container_width=True)
                
            else:
                st.warning("Not enough historical data to generate a reliable prediction.")
        else:
            st.error("Failed to fetch stock data. Please check the symbol and try again.")

# Disclaimer
st.sidebar.markdown("""
**Disclaimer:**  
This app provides financial information for educational purposes only. 
It is not investment advice. Always conduct your own research before making investment decisions.
""")