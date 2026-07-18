# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 17:21:55 2026

@author: mc922
"""

#!/usr/bin/env python3

"""

Incremental FX Data Fetcher from Bloomberg

===========================================

 

This script incrementally fetches FX forward and volatility data from Bloomberg.

It only fetches data that doesn't already exist in the database, making it much

faster than the full refresh script.

 

Usage:

    python get_data.py

"""

#%% import librarys

import sys

sys.path.append(r'c:\prod\fx')

import pandas as pd

from xbbg import blp

import sqlite3

from datetime import datetime, timedelta

from config import (fwd_directory, vol_directory, db_path, spots, fwd_tenors,

                   fwd_points, expiries, start_date, end_date)

from option_utilities import get_last_dtYMD, add_dtYMD_to_df, get_dates

 

#%% def get_next_business_day(last_dtYMD, business_days):

def get_next_business_day(last_dtYMD, business_days):

    """

    Find the next business day after last_dtYMD from the list of business days.

   

    Parameters:

    last_dtYMD (int): Date in YYYYMMDD format

    business_days (list): List of business days in YYYYMMDD format

   

    Returns:

    int or None: Next business day in YYYYMMDD format, or None if not found

    """

    for day in business_days:

        if day > last_dtYMD:

            return day

    return None

 

#%% def get_data(directory, ticker, start_date, end_date):

def get_data(directory, ticker, start_date, end_date):

    """

    Fetch historical data for a given Bloomberg ticker from start_date to end_date.

   

    Parameters:

    ticker (str): Bloomberg ticker symbol

    start_date (datetime.date): The start date for the data retrieval

    end_date (datetime.date): The end date for the data retrieval

   

    Returns:

    pd.DataFrame: DataFrame containing the historical data

    """

    tick = ticker.split(' ')[0]

   

    # Fetch data

    fields = ['px_last']

    df = blp.bdh(tickers=ticker, flds=fields, start_date=start_date, end_date=end_date)

    print(f"Fetched {df.shape[0]} rows for {ticker}")

   

    # Handle missing data or empty response

    if df.empty:

        print(f"No data returned for {ticker} from {start_date} to {end_date}")

        return pd.DataFrame()

   

    df = df.reset_index()

    # Rename the columns by keeping only the field names

    df.columns = [col[1] if isinstance(col, tuple) else col for col in df.columns]

   

    df.rename(columns={'index': 'ticker'}, inplace=True)

    fnout = directory + tick + ".csv"

    df['tick'] = tick

    df.rename(columns={df.columns[0]: 'date'}, inplace=True)

   

    # Append to existing CSV if it exists, otherwise create new

    try:

        existing_df = pd.read_csv(fnout)

        existing_df['date'] = pd.to_datetime(existing_df['date'])

        # Ensure new df date is also datetime

        df['date'] = pd.to_datetime(df['date'])

        # Remove duplicates and combine

        combined_df = pd.concat([existing_df, df]).drop_duplicates(subset=['date'], keep='last')

        combined_df = combined_df.sort_values('date')

        combined_df.to_csv(fnout, index=False)

    except FileNotFoundError:

        # Ensure date is datetime before saving

        df['date'] = pd.to_datetime(df['date'])

        df.to_csv(fnout, index=False)

   

    return df

 

#%% def get_incremental_data(fwddirectory, voldirectory, spots, tenors):

def get_incremental_data(fwddirectory, voldirectory, spots, tenors):

    """

    Incrementally fetch FX forward and volatility data from Bloomberg.

    Only fetches data that doesn't already exist.

    Uses business days calendar to determine next fetch date.

   

    Returns:

    tuple: (success_flag, forwards_df, vol_matrix_df)

    """

    try:

        # Generate today's date in YYYYMMDD format

        today_dtYMD = int(datetime.now().strftime('%Y%m%d'))

        print(f"Today's date: {today_dtYMD}")

       

        # Get list of business days from database

        business_days = get_dates()

        print(f"Business days calendar loaded: {len(business_days)} days available")

       

        # Get last date from database

        try:

            last_dtYMD = int(get_last_dtYMD('fwds'))

            print(f"Last date in database: {last_dtYMD}")

           

            # Check if database is already up to date

            if last_dtYMD >= today_dtYMD:

                print("Database is already up to date. No new data to fetch.")

                # Load existing data

                forwards = pd.read_csv(fwd_directory + "fx_pxs.csv")

                forwards['date'] = pd.to_datetime(forwards['date'])

                vol_matrix = pd.read_csv(vol_directory + "vol_matrix.csv")

                vol_matrix['date'] = pd.to_datetime(vol_matrix['date'])

                return True, forwards, vol_matrix

           

            # Find the next business day after last_dtYMD

            next_business_day = get_next_business_day(last_dtYMD, business_days)

           

            if next_business_day is None:

                print(f"No business days found after {last_dtYMD} in calendar.")

                print("Database is up to date or calendar needs updating.")

                forwards = pd.read_csv(fwd_directory + "fx_pxs.csv")

                forwards['date'] = pd.to_datetime(forwards['date'])

                vol_matrix = pd.read_csv(vol_directory + "vol_matrix.csv")

                vol_matrix['date'] = pd.to_datetime(vol_matrix['date'])

                return True, forwards, vol_matrix

           

            # Convert to date objects for Bloomberg API

            incremental_start = datetime.strptime(str(next_business_day), '%Y%m%d').date()

            end_date_date = datetime.now().date()

            print(f"Next business day to fetch: {next_business_day}")

            print(f"Fetching data from: {incremental_start} to {end_date_date}")

           

        except (ValueError, TypeError) as e:

            # No data exists, use full start date

            print(f"No existing data found (error: {e}). Fetching from start date.")

            incremental_start = start_date.date() if isinstance(start_date, datetime) else start_date

            end_date_date = datetime.now().date()

            print(f"Fetching from: {incremental_start} to {end_date_date}")

       

        fwds = []

       

        # Fetch spot rates

        for currency in spots:

            ticker = currency + " BGN Curncy"

            print(f"Fetching {ticker}...")

            fwd = get_data(fwddirectory, ticker, incremental_start, end_date_date)

            if not fwd.empty:

                fwds.append(fwd)

       

        # Fetch forward points

        for currency in spots:

            for point in fwd_points:

                ticker = currency + point + " BGN Curncy"

                print(f"Fetching {ticker}...")

                fwd = get_data(fwddirectory, ticker, incremental_start, end_date_date)

                if not fwd.empty:

                    fwds.append(fwd)

       

        # Combine and process forwards

        if fwds:

            fwds_df = pd.concat(fwds, ignore_index=True)

            fwds_df['date'] = pd.to_datetime(fwds_df['date'])

           

            # Load existing forwards if they exist

            try:

                existing_forwards = pd.read_csv(fwd_directory + "forwards.csv", index_col=0, parse_dates=True)

                # Combine and remove duplicates

                fwds_pivot = fwds_df.pivot(index='date', columns='tick', values='px_last')

                combined_forwards = pd.concat([existing_forwards, fwds_pivot]).sort_index()

                combined_forwards = combined_forwards[~combined_forwards.index.duplicated(keep='last')]

            except FileNotFoundError:

                combined_forwards = fwds_df.pivot(index='date', columns='tick', values='px_last')

           

            # Save combined forwards

            combined_forwards.to_csv(fwddirectory + "forwards.csv", index=True)

           

            # Create fx_pxs.csv with forward rates

            fx_forwards = combined_forwards.copy()

            fx_forwards['date'] = fx_forwards.index

            cols = []

           

            for currency in spots:

                fx_forwards[currency] = combined_forwards[currency]

                cols.append(currency)

                divisor = 10000

                if currency == 'USDJPY':

                    divisor = 100

                for tenor in tenors:

                    col = currency + tenor

                    cols.append(col)

                    # Calculate forward rate as spot rate + forward points

                    fwd_points_col = currency + tenor

                    if fwd_points_col in combined_forwards.columns:

                        fx_forwards[col] = combined_forwards[currency] + combined_forwards[fwd_points_col] / divisor

           

            fx_forwards = fx_forwards[['date'] + cols]

            fx_forwards.to_csv(fwd_directory + "fx_pxs.csv", index=False)

        else:

            # Load existing forwards if no new data

            fx_forwards = pd.read_csv(fwd_directory + "fx_pxs.csv")

            fx_forwards['date'] = pd.to_datetime(fx_forwards['date'])

       

        # Fetch volatility data

        deltas = [10, 25]

        vols = []

       

        # ATM vols

        for currency in spots:

            for exp in expiries:

                ticker = currency + "V" + exp + " BGN Curncy"

                print(f"Fetching {ticker}...")

                vol = get_data(voldirectory, ticker, incremental_start, end_date_date)

                if not vol.empty:

                    vols.append(vol)

       

        # Risk reversal vols

        for currency in spots:

            for exp in expiries:

                for d in deltas:

                    ticker = currency + str(d) + "R" + exp + " BGN Curncy"

                    print(f"Fetching {ticker}...")

                    vol = get_data(voldirectory, ticker, incremental_start, end_date_date)

                    if not vol.empty:

                        vols.append(vol)

       

        # Butterfly vols

        for currency in spots:

            for exp in expiries:

                for d in deltas:

                    ticker = currency + str(d) + "B" + exp + " BGN Curncy"

                    print(f"Fetching {ticker}...")

                    vol = get_data(voldirectory, ticker, incremental_start, end_date_date)

                    if not vol.empty:

                        vols.append(vol)

       

        # Process volatility matrix

        if vols:

            vols_df = pd.concat(vols, ignore_index=True)

            vols_df['date'] = pd.to_datetime(vols_df['date'])

           

            # Load existing vol inputs if they exist

            try:

                existing_vols = pd.read_csv(vol_directory + "vol_inputs.csv", index_col=0, parse_dates=True)

                vols_pivot = vols_df.pivot(index='date', columns='tick', values='px_last')

                combined_vols = pd.concat([existing_vols, vols_pivot]).sort_index()

                combined_vols = combined_vols[~combined_vols.index.duplicated(keep='last')]

            except FileNotFoundError:

                combined_vols = vols_df.pivot(index='date', columns='tick', values='px_last')

           

            combined_vols.to_csv(vol_directory + "vol_inputs.csv", index=True)

           

            # Create vol_matrix

            vol_matrix = combined_vols.copy()

            vol_matrix['date'] = vol_matrix.index

            cols_to_extract = ['date']

           

            for currency in spots:

                for exp in expiries:

                    newcol = currency + exp

                    col = currency + "V" + exp

                    col1 = newcol + "50C"

                    col2 = newcol + "50P"

                    vol_matrix[col1] = combined_vols[col]

                    vol_matrix[col2] = combined_vols[col]

                    cols_to_extract.append(col1)

                    cols_to_extract.append(col2)

                   

                    for delta in deltas:

                        newcol2 = newcol + str(delta)

                        col1 = newcol2 + "C"

                        col2 = newcol2 + "P"

                        cols_to_extract.append(col1)

                        cols_to_extract.append(col2)

                       

                        colr = currency + str(delta) + "R" + exp

                        colb = currency + str(delta) + "B" + exp

                        if colr in combined_vols.columns and colb in combined_vols.columns:

                            vol_matrix[newcol2 + "C"] = combined_vols[col] + combined_vols[colr] / 2 + combined_vols[colb]

                            vol_matrix[newcol2 + "P"] = combined_vols[col] - combined_vols[colr] / 2 + combined_vols[colb]

           

            vol_matrix = vol_matrix[cols_to_extract]

            vol_matrix.to_csv(vol_directory + "vol_matrix.csv", index=False)

        else:

            # Load existing vol matrix if no new data

            vol_matrix = pd.read_csv(vol_directory + "vol_matrix.csv")

            vol_matrix['date'] = pd.to_datetime(vol_matrix['date'])

       

        print("Data fetch complete!")

        return True, fx_forwards, vol_matrix

       

    except Exception as e:

        print(f"Error in getting incremental data: {e}")

        import traceback

        traceback.print_exc()

        return False, None, None

 

#%% def csv_to_sqlite_incremental(csv_file, table_name):

def csv_to_sqlite_incremental(csv_file, table_name):

    """

    Incrementally updates SQLite table with new data from CSV.

    Only inserts rows that don't already exist (based on date and ticker).

   

    Args:

    - csv_file (str): Path to the CSV file

    - table_name (str): Name of the SQLite table

   

    Returns:

    - bool: Success flag

    """

    try:

        conn = sqlite3.connect(db_path)

       

        # Read the CSV file

        df = pd.read_csv(csv_file)

        if 'date' in df.columns:

            df['date'] = pd.to_datetime(df['date'])

        else:

            # If date is index, reset it

            df = pd.read_csv(csv_file, index_col=0, parse_dates=True)

            df = df.reset_index()

            df['date'] = pd.to_datetime(df['date'])

       

        # Transform to long format

        id_vars = ['date']

        value_vars = [col for col in df.columns if col != 'date']

        transformed_df = df.melt(id_vars=id_vars, value_vars=value_vars,

                                var_name='ticker', value_name='value')

        transformed_df = transformed_df.dropna(subset=['value'])

       

        # Add dtYMD column

        transformed_df['dtYMD'] = transformed_df['date'].dt.strftime('%Y%m%d').astype(int)

       

        # Check what data already exists

        existing_query = f"SELECT DISTINCT dtYMD, ticker FROM {table_name}"

        try:

            existing_df = pd.read_sql_query(existing_query, conn)

            if not existing_df.empty:

                existing_df['dtYMD'] = existing_df['dtYMD'].astype(int)

                # Merge to find new rows

                merged = transformed_df.merge(

                    existing_df,

                    on=['dtYMD', 'ticker'],

                    how='left',

                    indicator=True

                )

                new_rows = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])

               

                if new_rows.empty:

                    print(f"No new data to insert into {table_name}")

                    conn.close()

                    return True

               

                print(f"Inserting {len(new_rows)} new rows into {table_name}")

                new_rows.to_sql(table_name, conn, if_exists='append', index=False)

            else:

                # Table is empty, insert all

                print(f"Table {table_name} is empty. Inserting all {len(transformed_df)} rows.")

                transformed_df.to_sql(table_name, conn, if_exists='append', index=False)

        except pd.io.sql.DatabaseError:

            # Table doesn't exist, create it

            print(f"Table {table_name} doesn't exist. Creating with {len(transformed_df)} rows.")

            transformed_df.to_sql(table_name, conn, if_exists='replace', index=False)

       

        conn.commit()

        conn.close()

        print(f"Successfully updated table '{table_name}'.")

        return True

       

    except Exception as e:

        print(f"Error updating '{table_name}': {e}")

        import traceback

        traceback.print_exc()

        return False

 

#%% __main__

if __name__ == '__main__':

    print("=" * 80)

    print("INCREMENTAL FX DATA FETCHER")

    print("=" * 80)

   

    # Fetch incremental data

    got_data, fwds, vols = get_incremental_data(fwd_directory, vol_directory, spots, fwd_tenors)

   

    if got_data:

        # Update database with new data

        print("\nUpdating database...")

        fn1 = fwd_directory + "fx_pxs.csv"

        done1 = csv_to_sqlite_incremental(fn1, 'fwds')

        print(f"Forward data update: {'Success' if done1 else 'Failed'}")

       

        fn2 = vol_directory + "vol_matrix.csv"

        done2 = csv_to_sqlite_incremental(fn2, 'vols')

        print(f"Volatility data update: {'Success' if done2 else 'Failed'}")

       

        print("\n" + "=" * 80)

        print("INCREMENTAL DATA FETCH COMPLETE")

        print("=" * 80)

    else:

        print("Failed to fetch data. Please check errors above.")

 