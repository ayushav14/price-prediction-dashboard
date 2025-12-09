import yfinance as yf
import pandas as pd


def download_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download historical stock/crypto price data using yfinance.

    Parameters:
    - ticker (str): Stock symbol e.g. 'AAPL', 'TSLA', 'BTC-USD'
    - start (str): Start date 'YYYY-MM-DD'
    - end (str): End date 'YYYY-MM-DD'

    Returns:
    - DataFrame with close price only.
    """

    try:
        df = yf.download(ticker, start=start, end=end, progress=False)

        if df.empty:
            raise ValueError(f"No data found for ticker: {ticker}")

        df = df[['Close']].dropna()
        df.columns = ['close']

        return df

    except Exception as e:
        print(f"Error downloading data: {e}")
        return pd.DataFrame()
