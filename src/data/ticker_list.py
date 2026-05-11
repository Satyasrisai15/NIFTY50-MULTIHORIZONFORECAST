"""
NIFTY 50 Constituent Stock Symbols (NSE)
=========================================
All 50 stocks that constitute the NIFTY 50 index as of 2025.
Symbols use the Yahoo Finance NSE suffix (.NS) for yfinance compatibility.
Note: Index composition may change over time. This list represents a recent
snapshot. Minor historical deviations are acceptable for research purposes.
"""
NIFTY50_TICKERS = [
    "RELIANCE.NS",      
    "TCS.NS",           
    "HDFCBANK.NS",      
    "INFY.NS",          
    "ICICIBANK.NS",     
    "HINDUNILVR.NS",    
    "ITC.NS",           
    "SBIN.NS",          
    "BHARTIARTL.NS",    
    "KOTAKBANK.NS",     
    "LT.NS",            
    "AXISBANK.NS",      
    "ASIANPAINT.NS",    
    "MARUTI.NS",        
    "HCLTECH.NS",       
    "SUNPHARMA.NS",     
    "TATAMOTORS.NS",    
    "TITAN.NS",         
    "BAJFINANCE.NS",    
    "WIPRO.NS",         
    "NTPC.NS",          
    "ONGC.NS",          
    "ULTRACEMCO.NS",    
    "POWERGRID.NS",     
    "M&M.NS",           
    "JSWSTEEL.NS",      
    "TATASTEEL.NS",     
    "ADANIENT.NS",      
    "ADANIPORTS.NS",    
    "COALINDIA.NS",     
    "BAJAJFINSV.NS",    
    "TECHM.NS",         
    "NESTLEIND.NS",     
    "DRREDDY.NS",       
    "INDUSINDBK.NS",    
    "DIVISLAB.NS",      
    "CIPLA.NS",         
    "GRASIM.NS",        
    "BRITANNIA.NS",     
    "APOLLOHOSP.NS",    
    "EICHERMOT.NS",     
    "HEROMOTOCO.NS",    
    "HINDALCO.NS",      
    "BPCL.NS",          
    "TRENT.NS",         
    "SHRIRAMFIN.NS",    
    "BEL.NS",           
    "BAJAJ-AUTO.NS",    
    "SBILIFE.NS",       
    "TATACONSUM.NS",    
]
NIFTY50_NAMES = [t.replace(".NS", "") for t in NIFTY50_TICKERS]
NUM_STOCKS = len(NIFTY50_TICKERS)
assert NUM_STOCKS == 50, f"Expected 50 tickers, got {NUM_STOCKS}"
