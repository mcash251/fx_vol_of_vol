# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 17:21:28 2026

@author: mc922
"""

#!/usr/bin/env python3

"""

Incremental SABR Model Fitting

================================

 

This script incrementally fits SABR parameters for FX options.

It only processes dates that don't already have SABR parameters,

making it much faster than the full refresh script.

 

Usage:

    python fit_data.py

"""

#%% import

import os

import sys

sys.path.append(r'c:\prod\fx')

print("Current Working Directory:", os.getcwd())

os.chdir("C:/prod/fx/")

print("Current Working Directory:", os.getcwd())

 

import pandas as pd

import numpy as np

from scipy.stats import norm

from scipy.optimize import minimize

import math

import sqlite3

from datetime import datetime

import time

from config import *

from option_utilities import *

 

#%% def sabr_calibration_objective(params, beta, strikes, vols, forward, time_to_expiry):

def sabr_calibration_objective(params, beta, strikes, vols, forward, time_to_expiry):

    """Objective function for SABR calibration."""

    alpha, rho, nu = params

    model_vols = np.array([sabr_volatility(alpha, beta, rho, nu, strike, forward, time_to_expiry)

                          for strike in strikes])

    return np.sum((model_vols - vols)**2)

 

 

def fit_sabr(forward, strikes, vols, time_to_expiry, beta=1.0):

    """

    Fit SABR model parameters for given market data.

   

    Args:

        forward: Forward price

        strikes: List of strike prices

        vols: List of market implied volatilities

        time_to_expiry: Time to expiry in years

        beta: Beta parameter (default 1.0)

   

    Returns:

        dict: SABR parameters {alpha, beta, rho, nu}

    """

    initial_params = np.array([0.2, -0.7, 1.1])  # Initial guess for [alpha, rho, nu]

    bounds = [(1e-6, None), (-1, 1), (0.005, None)]  # Bounds for [alpha, rho, nu]

   

    result = minimize(

        sabr_calibration_objective,

        initial_params,

        args=(beta, strikes, vols, forward, time_to_expiry),

        bounds=bounds,

        method='L-BFGS-B'

    )

   

    alpha, rho, nu = result.x

    return {'alpha': alpha, 'beta': beta, 'rho': rho, 'nu': nu}

 

#%% def get_missing_dates():

def get_missing_dates():

    """

    Get dates that have forward/vol data but no SABR parameters.

   

    Returns:

        list: List of dates (as integers) that need SABR fitting

    """

    conn = sqlite3.connect(db_path)

   

    try:

        # Get all dates with vol data

        vol_dates_query = "SELECT DISTINCT dtYMD FROM vols ORDER BY dtYMD"

        vol_dates_df = pd.read_sql_query(vol_dates_query, conn)

        vol_dates = set(vol_dates_df['dtYMD'].astype(int).tolist())

       

        # Get dates that already have SABR parameters

        try:

            sabr_dates_query = "SELECT DISTINCT dtYMD FROM sabr_parameters ORDER BY dtYMD"

            sabr_dates_df = pd.read_sql_query(sabr_dates_query, conn)

            sabr_dates = set(sabr_dates_df['dtYMD'].astype(int).tolist())

        except pd.io.sql.DatabaseError:

            # Table doesn't exist yet

            sabr_dates = set()

       

        # Find missing dates

        missing_dates = sorted(list(vol_dates - sabr_dates))

       

        conn.close()

        return missing_dates

       

    except Exception as e:

        conn.close()

        print(f"Error getting missing dates: {e}")

        return []

 

#%% def fit_sabr_incremental():

def fit_sabr_incremental():

    """

    Incrementally fit SABR parameters for dates that don't have them yet.

   

    Returns:

        pd.DataFrame: DataFrame with fitted SABR parameters

    """

    start_time = time.perf_counter()

   

    # Get dates that need SABR fitting

    missing_dates = get_missing_dates()

   

    if not missing_dates:

        print("All dates already have SABR parameters. Nothing to do.")

        return pd.DataFrame()

   

    print(f"Found {len(missing_dates)} dates that need SABR fitting")

    print(f"Date range: {min(missing_dates)} to {max(missing_dates)}")

   

    # Load forward and vol data

    forwards = pd.read_csv(fwd_directory + "fx_pxs.csv")

    forwards['date'] = pd.to_datetime(forwards['date'])

    forwards = add_dtYMD_to_df(forwards)

    forwards['dtYMD'] = forwards['dtYMD'].astype(int)

   

    vol_matrix = pd.read_csv(vol_directory + "vol_matrix.csv")

    vol_matrix['date'] = pd.to_datetime(vol_matrix['date'])

    vol_matrix = add_dtYMD_to_df(vol_matrix)

    vol_matrix['dtYMD'] = vol_matrix['dtYMD'].astype(int)

   

    # Filter to only missing dates

    forwards = forwards[forwards['dtYMD'].isin(missing_dates)]

    vol_matrix = vol_matrix[vol_matrix['dtYMD'].isin(missing_dates)]

   

    if forwards.empty or vol_matrix.empty:

        print("No data found for missing dates. Exiting.")

        return pd.DataFrame()

   

    # Configuration

    curncys = ['EURUSD', 'AUDUSD', 'GBPUSD', 'USDJPY', 'USDCAD']

    tenors = ['1M', '2M', '3M', '4M', '6M']

    tenor_terms = {'1M': 1/12, '2M': 2/12, '3M': 3/12, '4M': 4/12, '6M': 6/12}

    deltas = [10, 25, 50]

    option_types = ['C', 'P']

   

    params = []

    cols = ['dtYMD', 'currency', 'tenor', 'alpha', 'beta', 'rho', 'nu']

   

    total_combinations = len(missing_dates) * len(curncys) * len(tenors)

    processed = 0

   

    print(f"\nFitting SABR parameters for {total_combinations} currency/tenor/date combinations...")

   

    for cur in curncys:

        for dt in missing_dates:

            for ten in tenors:

                try:

                    vols = []

                    strikes = []

                    thisparam = []

                   

                    colname = cur + ten

                    if colname not in forwards.columns:

                        continue

                   

                    fwd_data = forwards.loc[forwards['dtYMD'] == dt, colname]

                    if fwd_data.empty:

                        continue

                   

                    fwd = fwd_data.iloc[0]

                    term = tenor_terms[ten]

                   

                    # Collect vols and strikes for all delta/type combinations

                    for d in deltas:

                        for typ in option_types:

                            colname2 = cur + ten + str(d) + typ

                            if colname2 not in vol_matrix.columns:

                                continue

                           

                            vol_data = vol_matrix.loc[vol_matrix['dtYMD'] == dt, colname2]

                            if vol_data.empty:

                                continue

                           

                            thisvol = vol_data.iloc[0] / 100

                            vols.append(thisvol)

                            thisstrike = get_strike_with_deltas(fwd, thisvol, term, d, typ)

                            strikes.append(thisstrike)

                   

                    # Need at least 3 data points to fit SABR

                    if len(vols) < 3:

                        continue

                   

                    # Fit SABR

                    thisparam.append(dt)

                    thisparam.append(cur)

                    thisparam.append(ten)

                   

                    param = fit_sabr(fwd, strikes, vols, term)

                   

                    thisparam.append(param['alpha'])

                    thisparam.append(param['beta'])

                    thisparam.append(param['rho'])

                    thisparam.append(param['nu'])

                   

                    params.append(thisparam)

                    processed += 1

                   

                    if processed % 50 == 0:

                        print(f"Processed {processed}/{total_combinations} combinations...")

                       

                except Exception as e:

                    print(f"Error fitting SABR for {cur} {ten} on {dt}: {e}")

                    continue

   

    if not params:

        print("No SABR parameters were fitted.")

        return pd.DataFrame()

   

    # Create DataFrame

    df = pd.DataFrame(params, columns=cols)

    print(f"\nFitted SABR parameters for {len(df)} combinations")

    print(df.head())

   

    end_time = time.perf_counter()

    print(f"\nExecution time: {end_time - start_time:.2f} seconds")

   

    return df

 

#%% def update_sabr_database(new_params_df):

def update_sabr_database(new_params_df):

    """

    Append new SABR parameters to database.

   

    Args:

        new_params_df: DataFrame with new SABR parameters

    """

    if new_params_df.empty:

        print("No new parameters to insert.")

        return

   

    conn = sqlite3.connect(db_path)

   

    try:

        # Check if table exists

        try:

            existing_query = "SELECT COUNT(*) FROM sabr_parameters"

            pd.read_sql_query(existing_query, conn)

            table_exists = True

        except pd.io.sql.DatabaseError:

            table_exists = False

       

        if table_exists:

            # Check for duplicates

            existing_query = "SELECT dtYMD, currency, tenor FROM sabr_parameters"

            existing_df = pd.read_sql_query(existing_query, conn)

           

            if not existing_df.empty:

                # Merge to find truly new rows

                merged = new_params_df.merge(

                    existing_df,

                    on=['dtYMD', 'currency', 'tenor'],

                    how='left',

                    indicator=True

                )

                new_rows = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])

               

                if new_rows.empty:

                    print("All parameters already exist in database.")

                    conn.close()

                    return

               

                print(f"Inserting {len(new_rows)} new SABR parameter rows...")

                new_rows.to_sql("sabr_parameters", con=conn, if_exists="append", index=False)

            else:

                print(f"Inserting {len(new_params_df)} SABR parameter rows (table was empty)...")

                new_params_df.to_sql("sabr_parameters", con=conn, if_exists="append", index=False)

        else:

            print(f"Creating sabr_parameters table with {len(new_params_df)} rows...")

            new_params_df.to_sql("sabr_parameters", con=conn, if_exists="replace", index=False)

       

        conn.commit()

        print("Database update complete!")

       

    except Exception as e:

        print(f"Error updating database: {e}")

        import traceback

        traceback.print_exc()

    finally:

        conn.close()

 

#%% if __name__ == '__main__':

if __name__ == '__main__':

    print("=" * 80)

    print("INCREMENTAL SABR MODEL FITTING")

    print("=" * 80)

   

    start = time.time()

   

    # Fit SABR for missing dates

    new_params_df = fit_sabr_incremental()

   

    if not new_params_df.empty:

        # Update database

        update_sabr_database(new_params_df)

       

        print("\n" + "=" * 80)

        print("INCREMENTAL SABR FITTING COMPLETE")

        print("=" * 80)

        print(f"Total execution time: {time.time() - start:.2f} seconds")

    else:

        print("\nNo new SABR parameters to fit.")

 