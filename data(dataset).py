import time
import pandas as pd
import requests

# 1. Sites Dictionary (Rajasthan, Karnataka, Tamil Nadu)
sites = {
    # Arid Zone — Rajasthan
    "RJ_Jodhpur": {
        "lat": 26.2389,
        "lon": 73.0243,
        "state": "Rajasthan",
        "zone": "Arid",
    },
    "RJ_Jaisalmer": {
        "lat": 26.9157,
        "lon": 70.9083,
        "state": "Rajasthan",
        "zone": "Arid",
    },
    # Semi-Arid Plateau — Karnataka
    "KA_Bengaluru": {
        "lat": 12.9716,
        "lon": 77.5946,
        "state": "Karnataka",
        "zone": "Semi-Arid",
    },
    "KA_Belagavi": {
        "lat": 15.8497,
        "lon": 74.4977,
        "state": "Karnataka",
        "zone": "Semi-Arid",
    },
    # Humid Coastal — Tamil Nadu
    "TN_Chennai": {
        "lat": 13.0827,
        "lon": 80.2707,
        "state": "Tamil Nadu",
        "zone": "Humid Coastal",
    },
    "TN_Madurai": {
        "lat": 9.9252,
        "lon": 78.1198,
        "state": "Tamil Nadu",
        "zone": "Humid Coastal",
    },
}

# 2. Parameters list (NASA POWER uses 'ALLSKY_SFC_SW_DIFF' for DHI)
PARAMS = [
    "ALLSKY_SFC_SW_DWN",  # GHI — primary target
    "ALLSKY_SFC_SW_DNI",  # DNI — feature
    "ALLSKY_SFC_SW_DIFF",  # DHI — mapped back to ALLSKY_SFC_SW_DHI
    "CLRSKY_SFC_SW_DWN",  # Clear-sky GHI — baseline reference
    "T2M",  # Temperature at 2m
    "RH2M",  # Relative Humidity at 2m
    "WS10M",  # Wind Speed at 10m
    "CLOUD_AMT",  # Cloud Amount
]

YEARS_5YR = [2019, 2020, 2021, 2022, 2023]
YEARS_3YR = [2021, 2022, 2023]
YEARS_1YR = [2023]


def fetch_single_year(site_name, info, year, max_retries=3):
    """Fetches 1 full calendar year of hourly data for a single site with retry support."""
    base_url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    params = {
        "parameters": ",".join(PARAMS),
        "community": "RE",
        "longitude": info["lon"],
        "latitude": info["lat"],
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
        "time-standard": "LST",
    }

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(base_url, params=params, timeout=30)
            response.raise_for_status()
            json_data = response.json()["properties"]["parameter"]

            df = pd.DataFrame(json_data)
            df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
            df.index.name = "timestamp"

            df = df.rename(columns={"ALLSKY_SFC_SW_DIFF": "ALLSKY_SFC_SW_DHI"})
            df = df.replace(-999.0, 0.0)

            df["site_name"] = site_name
            df["state"] = info["state"]
            df["zone"] = info["zone"]
            df["latitude"] = info["lat"]
            df["longitude"] = info["lon"]

            return df
        except requests.RequestException as exc:
            print(
                f"  [!] Attempt {attempt}/{max_retries} failed for {site_name} ({year}): {exc}"
            )
            if attempt < max_retries:
                time.sleep(2 * attempt)

    print(f"  [X] Skipping {site_name} ({year}) after {max_retries} retries.")
    return None


def main():
    all_records = []

    for site_name, meta in sites.items():
        print(f"Fetching {site_name} ({meta['zone']})...")
        for yr in YEARS_5YR:
            df_yr = fetch_single_year(site_name, meta, yr)
            if df_yr is not None:
                all_records.append(df_yr)
            time.sleep(1.2)

    if not all_records:
        raise RuntimeError(
            "No data was downloaded. Check your network connection or NASA POWER API status."
        )

    master_5yr = pd.concat(all_records)
    master_3yr = master_5yr[master_5yr.index.year.isin(YEARS_3YR)]
    master_1yr = master_5yr[master_5yr.index.year.isin(YEARS_1YR)]

    file_5yr = "solar_cross_site_5yr_2019_2023.csv"
    file_3yr = "solar_cross_site_3yr_2021_2023.csv"
    file_1yr = "solar_cross_site_1yr_2023.csv"

    master_5yr.to_csv(file_5yr)
    master_3yr.to_csv(file_3yr)
    master_1yr.to_csv(file_1yr)

    print("\nSaved separate datasets:")
    print(f"  1-Year (2023):      {file_1yr} ({len(master_1yr):,} rows)")
    print(f"  3-Year (2021–2023): {file_3yr} ({len(master_3yr):,} rows)")
    print(f"  5-Year (2019–2023): {file_5yr} ({len(master_5yr):,} rows)")


if __name__ == "__main__":
    main()