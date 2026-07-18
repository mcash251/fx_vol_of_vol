# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 17:02:53 2026

@author: mc922
"""

# -*- coding: utf-8 -*-

"""

Created on Sat Dec  7 11:28:31 2024

 

@author: MichaelCash

"""

 

#%% import libraries

import pandas as pd

import sqlite3

from datetime import datetime, timedelta

from dateutil.relativedelta import relativedelta

import calendar

from pandas.tseries.offsets import BMonthEnd

import numpy as np

from scipy.stats import norm

import math

import time

import sqlite3

from scipy.interpolate import interp1d

from scipy.optimize import minimize

import warnings

from scipy.optimize import brentq

warnings.filterwarnings("ignore")

'''

# Optional mcquant imports - only needed for certain functions

try:

    from mcquant.common import OptionType, Utils, PricingMethod

    from mcquant.data import FXVolService

    from mcquant.data.api.fx_live import FXLiveData

    from mcquant.instruments import FXOption

    MCQUANT_AVAILABLE = True

except ImportError:

    MCQUANT_AVAILABLE = False

    # Create dummy classes if mcquant not available

    OptionType = None

    Utils = None

    PricingMethod = None

    FXVolService = None

    FXLiveData = None

    FXOption = None

'''

#from option_utilities import *

#from config import db_path, sofr_db_path

db_path = "s:\\mcgls\\prod\\database\\fx.db"

sofr_db_path =  "s:\\mcgls\\prod\\database\\sofr_rates.db"

#from FXOption_class import FXOption

#%% add_month(current_date,num):

def add_month(current_date,num):

    # Add 3 months

    months_later = current_date + relativedelta(months=num)

   

    # Adjust to the nearest business day

    months_business_day = (months_later + BMonthEnd(0))

    return months_business_day

#%%  adjust_date(date)

def adjust_date(date):

    if date.weekday() == 5:  # Saturday

        date = date + relativedelta(days=2)

    elif date.weekday() == 6:  # Sunday

        date = date + relativedelta(days=1)

    return date

 

#%% convert_dtYMD_to_datetime(dtYMD):

def convert_dtYMD_to_datetime(dtYMD):

    # Convert to datetime object

    return datetime.strptime(str(dtYMD), "%Y%m%d")


#%%  convert_datetime_to_dtYMD(date):

def convert_datetime_to_dtYMD(date):

    # Convert to datetime object

    return int(date.strftime("%Y%m%d"))

#%% get_current_option_portfolio(dtYMD3m,dtYMD6m)

def get_current_option_portfolio(dtYMD3m,dtYMD6m):

    conn = sqlite3.connect(db_path)

    query  = "select * from options where expiryYMD > " + str(dtYMD3m) + "  and expiryYMD < " + str(dtYMD6m)

    port= pd.read_sql_query(query,conn)

    return port

 

#%%  get_last_date_in_table(path,table)

def get_last_date_in_table(path,table):

    """Fetch the last date in the sofr_rates table."""

    conn = sqlite3.connect(path)

    try:

        query = "SELECT MAX(dtYMD) FROM " + table

        dtYMD = pd.read_sql_query(query, conn).iloc[0, 0]

        date = convert_dtYMD_to_datetime(dtYMD)

        return dtYMD,date if dtYMD else None

    finally:

        conn.close()

#%%   parse_tick(tick):

def parse_tick(tick):

    l = len(tick)

    currency = tick[:6]  # First 6 characters are the currency

    tenor = tick[6:8]    # Last 2 characters are the tenor

    delta = int(tick[l-3:l-1])  # If length is 10, delta is in characters 7-8

    term = int(tenor[:-1]) / 12

    optiontype = tick[-1]

    return currency, delta, tenor, term,optiontype

#%%   parse_tick_fwds(tick)

def parse_tick_fwds(tick):

    currency = tick[:6]  # First 6 characters are the currency

    if (len(tick)>6):

        tenor = tick[6:8]    # Last 2 characters are the tenor

        term = int(tenor[:-1]) / 12

    else:

        term = 0.0

    return currency, term

#%%  get_sofr_rates(dtYMD

def get_sofr_rates(dtYMD):

    last_dtYMD,last_date = get_last_date_in_table(sofr_db_path,"sofr_rates")

    last_dtYMD  = last_dtYMD

    conn = sqlite3.connect(sofr_db_path)

    query = "select * from sofr_rates where dtYMD = " + str(last_dtYMD)

    df = pd.read_sql_query(query,conn)

    if 'date' in df.columns.values:

        df = df.drop(columns=['date'])

    if 'dtYMD' in df.columns.values:

        df = df.drop(columns=['dtYMD'])

 

    rates = []

    for col in df.columns.values:

        rates.append(df[col].iloc[0])

    conn.close()

    return rates

 

#%%  get_interpolated_sofr_rate(term,terms,rates):

def get_interpolated_sofr_rate(term,terms,rates):

    # Perform linear interpolation

    interpolated_rate = np.interp(term, terms, rates)

    return interpolated_rate

 

#%% get_interpolated_sofr_rate2(term: float, df: pd.DataFrame) -> float:

def get_interpolated_sofr_rate2(term: float, df: pd.DataFrame) -> float:

    """

    Linearly interpolate 'value' at a given 'term' from a forwards-style DataFrame.

    Expects columns: 'term' (years as float), 'value' (rate/price as float).

    Handles strings, NaNs, duplicates, and sorting.

    """

    if df is None or df.empty:

        raise ValueError("get_interpolated_sofr_rate2: input DataFrame is empty")

 

    tmp = df[['term', 'value']].copy()

 

    # Force numeric

    tmp['term']  = pd.to_numeric(tmp['term'], errors='coerce')

    tmp['value'] = pd.to_numeric(tmp['value'], errors='coerce')

 

    # Drop bad rows

    tmp = tmp.dropna(subset=['term', 'value'])

 

    if tmp.empty:

        raise ValueError("get_interpolated_sofr_rate2: no valid numeric rows after cleaning")

 

    # If multiple rows per term (e.g., duplicates), average them

    tmp = tmp.groupby('term', as_index=False)['value'].mean()

 

    # Sort by term (ascending), required by np.interp

    tmp = tmp.sort_values('term')

 

    # If only one point, just return it (or you could raise)

    if len(tmp) == 1:

        return float(tmp['value'].iloc[0])

 

    x = tmp['term'].to_numpy(dtype=float)

    y = tmp['value'].to_numpy(dtype=float)

 

    # np.interp returns endpoint values outside the range by default (clamps)

    # If you prefer linear extrapolation: use np.interp with 'left'/'right' or do your own extrap.

    rate = float(np.interp(term, x, y))

    return rate

 

#%%  get_interpolated_rate(trade_date, forward_date)

# Get interpolated rate

def get_interpolated_rate(trade_date, forward_date):

    """

    Interpolate the rate for the given forward date based on the trade date.

    """

    # Convert to string in 'mm/dd/yyyy' format

    strdate = trade_date.strftime('%m/%d/%Y')

    with sqlite3.connect(sofr_db_path) as conn:

        df = pd.read_sql_query(

            "SELECT * FROM sofr_rates WHERE date = ?",

            conn,

            params=(strdate,)

        )

    df['maturity_date'] = pd.to_datetime(df['maturity_date'])

    df = df.sort_values('maturity_date')

 

 

    df.set_index('maturity_date', inplace=True)

    return pd.Series.interpolate(df['rate'], method='time').loc[forward_date]

#%% get_sofr_rate_with_2_lists(terms,rates,target_term)

def get_sofr_rate_with_2_lists(terms,rates,target_term): 

    return np.interp(target_term, terms, rates)

 

#%% get_rate_from_rates_with_term(rates, term):

def get_rate_from_rates_with_term(rates, term):

    try:

        rates_list = rates['rates']

        terms_list = rates['terms']

 

        domestic_rate =  get_sofr_rate_with_2_lists(terms_list,rates_list,term)

    except:

        domestic_rate = 4.0

    if not isinstance(domestic_rate,float):

        domestic_rate = 4.0

    return domestic_rate

 

#%% get_rate(rates, dtYMD) - compatibility wrapper

def get_rate(rates, dtYMD):

    """

    Compatibility wrapper for get_rate_from_rates_with_term.

    Uses a short-term rate (1 month) as default.

   

    Args:

        rates: Dict with 'rates' and 'terms' keys (from get_sofr_from_cache)

        dtYMD: Date (not used, kept for compatibility)

   

    Returns:

        float: Domestic risk-free rate

    """

    # Use 1 month rate as default

    default_term = 1/12.0  # 1 month

    return get_rate_from_rates_with_term(rates, default_term)

 

#%% update_fx_data(dtYMD,conn)

def update_fx_data(dtYMD,conn):

    query = "select * from fwds where dtYMD = "+str(dtYMD)

    rawdf = pd.read_sql_query(query,conn)

    rawdf.rename(columns={'value': 'fwd'}, inplace=True)

    fwds = rawdf

      

    query = "select * from vols where dtYMD = "+str(dtYMD)

    rawdf = pd.read_sql_query(query,conn)

    rawdf.rename(columns={'value': 'vol'}, inplace=True)

    vols = rawdf


    return fwds,vols

#%%  get_strike_with_deltas(f,sigma,t,delta,call_put)

def get_strike_with_deltas(f,sigma,t,delta,call_put):

    delta /= 100

    # Delta value for 25 delta put (which is -0.25 for a put option)

    if call_put.lower() in ['call', 'c']:

        sign = 1

    else:

        sign = -1

        delta = delta * -1

   

    # Inverse of the cumulative distribution function of the standard normal distribution

    #N_inv_d = -1*sign*norm.ppf(sign*d)

    Nd1 = -1*sign*norm.ppf(sign*delta)

   

    # Calculate the strike price using the Black-Scholes formula

    K = f * math.exp( Nd1 * sigma * math.sqrt(t) + 0.5 * sigma **2 * t)

    return K

 

#%% get_fwds_with_dtYMD(dtYMD)

def get_fwds_with_dtYMD(dtYMD):

    conn = sqlite3.connect(db_path)

     

    #fwds,vols, vol_df = update_fx_data(spots,fwd_points)

    fwds,vol_df = update_fx_data(dtYMD,conn)

    fwds[['currency', 'term']] = fwds['ticker'].apply(parse_tick_fwds).apply(pd.Series)

    conn.close()

    return fwds

 

#%% get_vol_df_with_dtYMD(dtYMD):

def get_vol_df_with_dtYMD(dtYMD):

    conn = sqlite3.connect(db_path)

     

    fwds,vol_df = update_fx_data(dtYMD,conn)

   

    # Apply the parsing function to the DataFrame

    vol_df['vol'] /= 100

    vol_df[['currency', 'delta', 'tenor', 'term','type']] = vol_df['ticker'].apply(parse_tick).apply(pd.Series)

 

    # Create a combined tenor column in vols_df to match fwds tenor

    vol_df['currency_tenor'] = vol_df['currency'] + vol_df['tenor']

   

    # Map the forward prices to vols_df using the tenor as a key

    vol_df['forward'] = vol_df['currency_tenor'].map( fwds.set_index('ticker')['fwd'])

    # Calculate strike and add it as a new column

    for index,row in vol_df.iterrows():

        f = float(vol_df.at[index,'forward'])

        sigma = float(vol_df.at[index,'vol'])

        t = float(vol_df.at[index,'term'])

        delta = float(vol_df.at[index,'delta'])

        call_put = vol_df.at[index,'type']

        strike = get_strike_with_deltas(f, sigma, t, delta, call_put)

        vol_df.at[index,'strike'] = strike

    conn.close()

    return vol_df

#%% def sabr_volatility(alpha, beta, rho, nu, F, K, T):

def sabr_volatility(alpha, beta, rho, nu, F, K, T):

    """

    Calculate the SABR model implied volatility.

 

    :param alpha: SABR parameter

    :param beta: SABR parameter, 0 <= beta <= 1

    :param rho: SABR parameter, -1 <= rho <= 1

    :param nu: SABR parameter

    :param F: Forward price

    :param K: Strike price

    :param T: Time to expiry

    :return: SABR implied volatility

    """

    try:

        # Avoid division by zero

        if F == K:

            fk_beta = 1

        else:

            fk_beta = ((F * K) ** ((1 - beta) / 2))

   

        z = (nu / alpha) * fk_beta * np.log(F / K)

        x_z = np.log((np.sqrt(1 - 2 * rho * z + z ** 2) + z - rho) / (1 - rho))

       

        # Avoid division by zero

        if z == 0:

            volatility = alpha * fk_beta * (1 + ((1 - beta) ** 2 * alpha ** 2 / (24 * fk_beta ** 2) + (2 - 3 * rho ** 2) * nu ** 2 / 24) * T)

        else:

            volatility = alpha * (z / x_z) * (1 + ((1 - beta) ** 2 * alpha ** 2 / (24 * fk_beta ** 2) + (2 - 3 * rho ** 2) * nu ** 2 / 24) * T)

       

        return volatility

    except:

        print("error in sabr_vol, returning alpha!!")

        return alpha

#%% def get_strike(f,sigma,t,delta,call_put):

def get_strike(f,sigma,t,delta,call_put):

    # Delta value for 25 delta put (which is -0.25 for a put option)

    if call_put.lower() in ['call', 'c']:

        d = 0.5 + (0.5 - delta)   # Note: N(-0.25) = 1 - N(0.25) = N(0.75)

    else:

        d = -1 * delta   # Note: N(-0.25) = 1 - N(0.25) = N(0.75)

   

    # Inverse of the cumulative distribution function of the standard normal distribution

    N_inv_d = norm.ppf(d)

   

    # Calculate the strike price using the Black-Scholes formula

    K = f + sigma * f * math.pow(t, 0.5) * N_inv_d

    return K

#%% def fit_sabr(F, strikes, vols, T):

def fit_sabr(F, strikes, vols, T):

    """

    Fit SABR model to market data with beta fixed at 1.

 

    Args:

    - F (float): Forward price.

    - strikes (array): Array of strike prices.

    - vols (array): Array of implied volatilities.

    - T (float): Time to maturity.

 

    Returns:

    - dict: Fitted SABR parameters (alpha, rho, nu).

    """

    def loss(params,beta,K,vols,F,T):

        alpha,  rho, nu = params

        if not ((-1 <= rho <= 1) and (alpha > 0) and (nu > 0) ):

            return np.inf  # Invalid parameter range

        sabr_vols = [sabr_volatility(float(alpha), float(beta), float(rho), float(nu), float(F), float(K), float(T)) for K in strikes]  # Beta fixed at 1

        return np.sum((np.array(sabr_vols) - np.array(vols))**2)

    beta = 1.0

    initial_params = np.array([0.1, -0.70, 1.1])  # Initial guesses for alpha, rho, nu

    bounds = [(1e-6, None), (-1, 1), (0.05, None)]  # Bounds for alpha, rho, nu

    #result = minimize(loss, initial_guess, bounds=bounds, method='L-BFGS-B')

    result = minimize(loss, initial_params, args=(beta,strikes, vols, F, T), bounds=bounds, method='L-BFGS-B')

 

    if result.success:

        return {'alpha': result.x[0], 'beta': beta, 'rho': result.x[1], 'nu': result.x[2]}  # Beta fixed at 1

    else:

        return None

 

 

#%%  get_SABR_cube_with_dtYMD(dtYMD):

def get_SABR_cube_with_dtYMD(dtYMD): 

    vol_df = get_vol_df_with_dtYMD(dtYMD)

    sabr_params = []

 

    for (currency, term), group in vol_df.groupby(['currency', 'term']):

        strikes = group['strike'].values

        vols = group['vol'].values

        F = group['forward'].iloc[0]

        T = term

 

        params = fit_sabr(F, strikes, vols, T)

        if params:

            sabr_params.append({

                'currency': currency,

                'term': term,

                'alpha': params['alpha'],

                'beta': params['beta'],  # Always 1

                'rho': params['rho'],

                'nu': params['nu']

            })

 

    # Convert to DataFrame

    sabr_df = pd.DataFrame(sabr_params)

    return sabr_df

#%%  get_sabr_parameters_with_dtYMD(dtYMD):

def get_sabr_parameters_with_dtYMD(dtYMD):

    conn = sqlite3.connect(db_path)

     

    fwds,vol_df = update_fx_data(dtYMD,conn)

   

    # Apply the parsing function to the DataFrame

    vol_df['vol'] /= 100

    vol_df[['currency', 'delta', 'tenor', 'term','type']] = vol_df['ticker'].apply(parse_tick).apply(pd.Series)

 

    # Create a combined tenor column in vols_df to match fwds tenor

    vol_df['currency_tenor'] = vol_df['currency'] + vol_df['tenor']

   

    # Map the forward prices to vols_df using the tenor as a key

    vol_df['forward'] = vol_df['currency_tenor'].map( fwds.set_index('ticker')['fwd'])

    # Calculate strike and add it as a new column

    for index,row in vol_df.iterrows():

        f = float(vol_df.at[index,'forward'])

        sigma = float(vol_df.at[index,'vol'])

        t = float(vol_df.at[index,'term'])

        delta = float(vol_df.at[index,'delta'])

        call_put = vol_df.at[index,'type']

        strike = get_strike_with_deltas(f, sigma, t, delta, call_put)

        vol_df.at[index,'strike'] = strike

    conn.close()

    return vol_df

 

#%%  interpolate_sabr_params(sabr_df, currency, term):

 

def interpolate_sabr_params(sabr_df, currency, term):

    """

    Interpolates SABR parameters for a given currency and term.

 

    Args:

        sabr_df (pd.DataFrame): DataFrame with columns ['currency', 'term', 'alpha', 'beta', 'rho', 'nu'].

        currency (str): Currency to filter.

        term (float): Term to interpolate.

 

    Returns:

        dict: Interpolated SABR parameters (alpha, beta, rho, nu).

    """

    # Filter the DataFrame for the given currency

    currency_data = sabr_df[sabr_df['currency'] == currency].copy()

 

    if currency_data.empty:

        raise ValueError(f"No data available for currency: {currency}")

 

    # Remove rows with None/NaN values in 'term' or any parameter columns

    required_cols = ['term', 'alpha', 'beta', 'rho', 'nu']

    for col in required_cols:

        if col in currency_data.columns:

            currency_data = currency_data[currency_data[col].notna()]

   

    if currency_data.empty:

        raise ValueError(f"No valid data points for currency: {currency} after removing NaN values")

 

    # Check if we have at least one data point

    if len(currency_data) < 1:

        raise ValueError(f"Insufficient data points for currency: {currency} (need at least 1, got {len(currency_data)})")

 

    # Interpolate each parameter

    interpolated_params = {}

    for param in ['alpha', 'beta', 'rho', 'nu']:

        if param not in currency_data.columns:

            raise ValueError(f"Parameter '{param}' not found in SABR DataFrame for currency: {currency}")

       

        # Filter out NaN values for this specific parameter

        valid_data = currency_data[['term', param]].dropna()

        if len(valid_data) < 1:

            raise ValueError(f"Insufficient valid data points for parameter '{param}' and currency: {currency}")

       

        # If only one point, return that value (no interpolation needed)

        if len(valid_data) == 1:

            interpolated_params[param] = float(valid_data[param].iloc[0])

        else:

            f = interp1d(valid_data['term'], valid_data[param], kind='linear', fill_value="extrapolate")

            interpolated_params[param] = float(f(term))

 

    return interpolated_params

#%%  get_sabr_vol(sabr_df, currency, term, F, K):

def get_sabr_vol(sabr_df, currency, term, F, K):

 

    """

    Get the SABR volatility for a given currency, term, forward, and strike.

 

    Args:

        sabr_df (pd.DataFrame): DataFrame with SABR parameters.

        currency (str): Currency for the volatility calculation.

        term (float): Term in years.

        F (float): Forward price.

        K (float): Strike price.

 

    Returns:

        float: SABR implied volatility.

    """

    # Interpolate SABR parameters

    params = interpolate_sabr_params(sabr_df, currency, term)

 

    # Calculate the SABR volatility

    return sabr_volatility(params['alpha'], params['beta'], params['rho'], params['nu'], F, K, term)

#%% def get_forward_with_fwds(fwds, currency, term):

def get_forward_with_fwds(fwds, currency, term):

    """

    Interpolates forward rate for a given currency and term.

 

    Args:

        fwds (pd.DataFrame): DataFrame with columns ['currency', 'term', 'fwd'] (or 'price').

        currency (str): Currency to filter.

        term (float): Term to interpolate (in years).

 

    Returns:

        float: Interpolated forward rate, or -1 if not found.

        If term > max term available, returns the last forward value.

    """

    # Filter the DataFrame for the given currency

    currency_data = fwds[fwds['currency'] == currency]

 

    if currency_data.empty:

        raise ValueError(f"No data available for currency: {currency}")

 

    # Get the maximum term available

    max_term = currency_data['term'].max()

   

    # If requested term is greater than max term, return the last forward

    if term > max_term:

        if 'forward' in currency_data.columns.values:

            # Get the forward at the maximum term

            max_term_row = currency_data[currency_data['term'] == max_term].iloc[0]

            return float(max_term_row['forward'])

        elif 'price' in currency_data.columns.values:

            # Get the price at the maximum term

            max_term_row = currency_data[currency_data['term'] == max_term].iloc[0]

            return float(max_term_row['price'])

        elif 'fwd' in currency_data.columns.values:

            # Get the price at the maximum term

            max_term_row = currency_data[currency_data['term'] == max_term].iloc[0]

            return float(max_term_row['fwd'])

        else:

            return -1

   

    # Interpolate for terms within the available range

    if 'forward' in currency_data.columns.values:

        f = interp1d(currency_data['term'], currency_data['forward'], kind='linear', fill_value="extrapolate")

        return float(f(term))

    elif 'price' in currency_data.columns.values:

        f = interp1d(currency_data['term'], currency_data['price'], kind='linear', fill_value="extrapolate")

        return float(f(term))

    elif 'fwd' in currency_data.columns.values:

        f = interp1d(currency_data['term'], currency_data['fwd'], kind='linear', fill_value="extrapolate")

        return float(f(term))

    else:

        return -1

   

#%% def black_scholes_fx(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call"):

def black_scholes_fx(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

    """

    Black-Scholes FX option pricing.

   

    Args:

        spot: Spot price (or forward price for Black-76)

        strike: Strike price

        time_to_expiry: Time to expiry in years

        volatility: Volatility (e.g., 0.15 for 15%)

        domestic_rate: Domestic risk-free rate

        option_type: "call"/"C" or "put"/"P"

        debug: If True, print debugging information

   

    Returns:

        Option price in base currency units

    """

    # Input validation

    if spot is None or strike is None or time_to_expiry is None or volatility is None or domestic_rate is None:

        if debug:

            print(f"ERROR: None input - spot={spot}, strike={strike}, T={time_to_expiry}, vol={volatility}, r={domestic_rate}")

        return np.nan

   

    # Convert to float and handle NaN

    try:

        spot = float(spot)

        strike = float(strike)

        time_to_expiry = float(time_to_expiry)

        volatility = float(volatility)

        domestic_rate = float(domestic_rate)

    except (ValueError, TypeError) as e:

        if debug:

            print(f"ERROR: Type conversion failed - {e}")

        return np.nan

   

    # Check for invalid values

    if np.isnan(spot) or np.isnan(strike) or np.isnan(time_to_expiry) or np.isnan(volatility) or np.isnan(domestic_rate):

        if debug:

            print(f"ERROR: NaN input - spot={spot}, strike={strike}, T={time_to_expiry}, vol={volatility}, r={domestic_rate}")

        return np.nan

   

    if spot <= 0 or strike <= 0 or time_to_expiry < 0 or volatility < 0:

        if debug:

            print(f"ERROR: Invalid input - spot={spot}, strike={strike}, T={time_to_expiry}, vol={volatility}, r={domestic_rate}")

        return np.nan

   

    # Normalize option_type

    option_type = str(option_type).lower().strip()

    if option_type in ['c', 'call']:

        option_type = "call"

    elif option_type in ['p', 'put']:

        option_type = "put"

    else:

        if debug:

            print(f"ERROR: Invalid option_type={option_type}")

        raise ValueError(f"Invalid option type: {option_type}. Must be 'call'/'C' or 'put'/'P'.")

   

    # Calculate d1 and d2

    if volatility * np.sqrt(time_to_expiry) == 0:

        d1 = 0

        d2 = 0

    else:

        try:

            d1 = (np.log(spot / strike) + (0.5 * volatility ** 2) * time_to_expiry) / (volatility * np.sqrt(time_to_expiry))

            d2 = d1 - volatility * np.sqrt(time_to_expiry)

        except Exception as e:

            if debug:

                print(f"ERROR: d1/d2 calculation failed - {e}")

            return np.nan

   

    # Discount factor

    df = np.exp(-domestic_rate * time_to_expiry)

   

    # Calculate option price

    try:

        if option_type == "call":

            price = spot * norm.cdf(d1) - strike * norm.cdf(d2)

        else:  # put

            price = strike * norm.cdf(-d2) - spot * norm.cdf(-d1)

       

        # Apply discount factor and notional (1M units)

        final_price = price * 1000000 * df

       

        if debug:

            print(f"black_scholes_fx: spot={spot:.4f}, strike={strike:.4f}, T={time_to_expiry:.4f}, vol={volatility:.4f}, r={domestic_rate:.4f}")

            print(f"  d1={d1:.4f}, d2={d2:.4f}, df={df:.4f}")

            print(f"  price={price:.6f}, final_price={final_price:.2f}")

       

        return final_price

    except Exception as e:

        if debug:

            print(f"ERROR: Price calculation failed - {e}, d1={d1}, d2={d2}")

        return np.nan

#%% def calculate_delta(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

def calculate_delta(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

    chg = 0.01

    price_up = black_scholes_fx(spot + chg, strike, time_to_expiry, volatility, domestic_rate, option_type, debug=False)

    price_dn = black_scholes_fx(spot - chg, strike, time_to_expiry, volatility, domestic_rate, option_type, debug=False)

    print(price_up,price_dn)

    delta = (price_up - price_dn)/(2*chg)

    return delta

#%% def calculate_gamma(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

def calculate_gamma(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

    chg = 0.01

    price_up = black_scholes_fx(spot + chg, strike, time_to_expiry, volatility, domestic_rate, option_type, debug=False)

    price_dn = black_scholes_fx(spot - chg, strike, time_to_expiry, volatility, domestic_rate, option_type, debug=False)

    price    = black_scholes_fx(spot , strike, time_to_expiry, volatility, domestic_rate, option_type, debug=False)

    gamma = (price_up + price_dn - 2* price)/(chg*chg)*spot

    return gamma

 

#%% def calculate_vega(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

def calculate_vega(spot, strike, time_to_expiry, volatility, domestic_rate, option_type="call", debug=False):

    chg = 0.01

    price_up = black_scholes_fx(spot , strike, time_to_expiry, volatility+chg, domestic_rate, option_type, debug=False)

    price_dn = black_scholes_fx(spot , strike, time_to_expiry, volatility-chg, domestic_rate, option_type, debug=False)

    vega = (price_up - price_dn)/(2*chg)

    return vega

 

#%% implied_volatility(option_price, spot, strike, time_to_expiry, domestic_rate, option_type="call", tol=1e-6, max_iter=100):

 

# Function to calculate implied volatility with numeric vega

def implied_volatility(option_price, spot, strike, time_to_expiry, domestic_rate, option_type="call", tol=1e-6, max_iter=100):

    # Initial guess for volatility

    vol = 0.2  # Initial guess

    epsilon = 1e-5  # Small change for numerical derivative

   

    for i in range(max_iter):

        # Calculate the price using the current guess of volatility

        price = black_scholes_fx(spot, strike, time_to_expiry, vol, domestic_rate, option_type)

       

        # Calculate vega numerically

        price_up = black_scholes_fx(spot, strike, time_to_expiry, vol + epsilon, domestic_rate, option_type)

        price_down = black_scholes_fx(spot, strike, time_to_expiry, vol - epsilon, domestic_rate, option_type)

        vega = (price_up - price_down) / (2 * epsilon)  # Central difference method

       

        # Update volatility estimate

        diff = price - option_price  # Difference between calculated and observed price

        if abs(diff) < tol:  # Convergence check

            return vol

        vol -= diff / vega  # Newton-Raphson step

 

    raise ValueError("Implied volatility did not converge within the maximum number of iterations")

 

#%% black_scholes_greeks(spot, strike, time_to_expiry, volatility, risk_free_rate_domestic,  option_type="call"):

# Black-Scholes Greeks calculation function

def black_scholes_greeks(spot, strike, time_to_expiry, volatility, risk_free_rate_domestic,  option_type="call"):

    if volatility * np.sqrt(time_to_expiry) == 0:

        d1 = 0

    else:

        d1 = (np.log(spot / strike) + (0.5 * volatility ** 2) * time_to_expiry) / (volatility * np.sqrt(time_to_expiry))

       

    #d1 = (np.log(spot / strike) +  (0.5 * volatility ** 2) * time_to_expiry) / (volatility * np.sqrt(time_to_expiry))

    d2 = d1 - volatility * np.sqrt(time_to_expiry)

    df = np.exp(-risk_free_rate_domestic*time_to_expiry)

   

    if option_type.lower() == "call" or option_type.lower() == "c":

        delta = norm.cdf(d1)

    elif option_type.lower() == "put" or option_type.lower() == "p":

        delta = -1 * norm.cdf(-d1)

    else:

        raise ValueError("Invalid option type. Must be 'call' or 'put'.")

 

    gamma = norm.pdf(d1) / (spot * volatility * np.sqrt(time_to_expiry))

    vega = spot *  norm.pdf(d1) * np.sqrt(time_to_expiry)

   

    if option_type.lower() == "call" or option_type.lower() == "c":

        theta = (-spot  * norm.pdf(d1) * volatility / (2 * np.sqrt(time_to_expiry))

                 - risk_free_rate_domestic * strike *  norm.cdf(d2) )

    elif option_type.lower() == "put" or option_type.lower() == "p":

        theta = (-spot *  norm.pdf(d1) * volatility / (2 * np.sqrt(time_to_expiry))

                 + risk_free_rate_domestic * strike *  norm.cdf(-d2))

    else:

        theta = 0.0

 

    volga = d1 * d2 *  norm.pdf(d1) * (volatility ** 2)

   

    

    greeks = {

        "delta": delta,

        "gamma": gamma*spot,

        "vega": vega ,

        "theta": theta / 365,

        "volga": volga

    }

    return greeks

 

#%% sabr_volga(F, K, T, alpha, beta, rho, nu,r, option_type, h=1e-5):

# Numerical calculation of volga

def sabr_volga(F, K, T, alpha, beta, rho, nu,r, option_type, h=1e-2):

    """ Computes volga (second derivative of implied vol w.r.t. vol-of-vol). Parameters: h : Small perturbation for finite differences. """

    # First-order perturbations in nu    

    sigma_plus = sabr_volatility( alpha, beta, rho, nu + h,F, K, T)

    sigma_minus = sabr_volatility( alpha, beta, rho, nu - h, F, K, T)

    # Second-order perturbation (central finite difference)

    

    # Volga

    price_up_vol = black_scholes_fx(F, K, T, sigma_plus,  r,option_type)

    price_dn_vol = black_scholes_fx(F, K, T, sigma_minus, r, option_type)

    volga = (price_up_vol - price_dn_vol) / (h * 2)

  

    return volga 

 

#%% get_last_dtYMD(table)

def get_last_dtYMD(table):

    conn = sqlite3.connect(db_path)

    query =  'select max(dtYMD) from ' + table

    sabr_df = pd.read_sql_query(query,conn)

    last_dtYMD = sabr_df['max(dtYMD)'][0]

    conn.close()

    return last_dtYMD

 

#%% add_dtYMD_to_df(df)

def add_dtYMD_to_df(df):

   

    # Add a new column 'dtYMD' with the formatted date

    df['dtYMD'] = df['date'].dt.strftime('%Y%m%d')

    return df

#%% get_dates

def get_dates():

    

    conn = sqlite3.connect(db_path)

    query = "select * from dates"

    dts = pd.read_sql_query(query,conn)

    dts['dtYMD'] = dts['closeYMD'].astype(int)

    dates = dts['dtYMD'].to_list()

   

    conn.close()    

    return dates

#%% get_fwd_dates

def get_fwd_dates():

    

    conn = sqlite3.connect(db_path)

    query = "select DISTINCT dtYMD from  fwds order by dtYMD"

    dts = pd.read_sql_query(query,conn)

    dates = dts['dtYMD'].to_list()

   

    conn.close()    

    return dates

#%% get_vols_dates

def get_vols_dates():

    

    conn = sqlite3.connect(db_path)

    query = "select DISTINCT dtYMD from  vols order by dtYMD"

    dts = pd.read_sql_query(query,conn)

    dates = dts['dtYMD'].to_list()

   

    conn.close()    

    return dates

#%% get_parameter_dates

def get_parameter_dates():

    

    conn = sqlite3.connect(db_path)

    query = "select DISTINCT dtYMD from  sabr_parameters order by dtYMD"

    dts = pd.read_sql_query(query,conn)

    dates = dts['dtYMD'].to_list()

   

    conn.close()    

    return dates

 

#%% def calculate_volga(K, F, r, alpha,beta,rho,nu, T, option_type) -> float:

def calculate_volga(K, F, r, alpha,beta,rho,nu, T, option_type) -> float:

 

    try:

        # Small volatility bump for numerical differentiation

        nu_bump = 0.1

       

        # Calculate price at current vol

        volup   = sabr_volatility(alpha, beta, rho, nu + nu_bump, F, K, T)

        priceup = black_scholes_fx(F, K,T,   volup, r, option_type)

               

        voldn   = sabr_volatility(alpha, beta, rho, nu -  nu_bump, F, K, T)

        pricedn = black_scholes_fx(F, K,T,   voldn, r, option_type)

       

        # Second derivative approximation

        volga = (priceup -  pricedn ) / (nu_bump * 2)

        return volga
