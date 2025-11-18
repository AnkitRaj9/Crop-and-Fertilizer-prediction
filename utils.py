import requests
from datetime import datetime, timedelta

def get_live_weather(latitude, longitude):
    """
    Fetches the latest daily weather data from the NASA POWER API.
    This version is more robust to handle missing data from the API.
    """
    print("--- Attempting to fetch weather data (v2) ---")
    print(f"Requesting for Lat: {latitude}, Lon: {longitude}")

    try:
        # Request data for the last 7 days to increase the chance of getting a valid recent entry
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7) 
        start_str = start_date.strftime('%Y%m%d')
        end_str = end_date.strftime('%Y%m%d')

        api_url = (
            f"https://power.larc.nasa.gov/api/temporal/daily/point?"
            f"parameters=T2M,RH2M,PRECTOTCORR&community=AG&"
            f"longitude={longitude}&latitude={latitude}&"
            f"start={start_str}&end={end_str}&format=JSON"
        )
        
        print(f"Constructed API URL: {api_url}")

        response = requests.get(api_url, timeout=15)
        print(f"API Response Status Code: {response.status_code}")
        response.raise_for_status()
        
        data = response.json()
        print("Successfully received JSON data.")
        
        # --- NEW, MORE ROBUST PARSING LOGIC ---
        params = data['properties']['parameter']
        t2m_data = params['T2M']
        rh2m_data = params['RH2M']
        prectotcorr_data = params['PRECTOTCORR']

        # Find the most recent valid data by iterating backwards
        last_valid_day = None
        for day_key in sorted(t2m_data.keys(), reverse=True):
            if t2m_data[day_key] > -999 and rh2m_data[day_key] > -999 and prectotcorr_data[day_key] > -999:
                last_valid_day = day_key
                break # Stop as soon as we find the first valid day from the end

        if last_valid_day is None:
            print("ERROR: No valid weather data found in the last 7 days. All values were -999.")
            return None

        temp = t2m_data[last_valid_day]
        humidity = rh2m_data[last_valid_day]
        rainfall = prectotcorr_data[last_valid_day]
        
        print(f"Found valid data for day {last_valid_day}.")
        print(f"Extracted values: Temp={temp}, Humidity={humidity}, Rainfall={rainfall}")

        print("--- Weather data fetch successful ---")
        return {
            'temperature': temp,
            'humidity': humidity,
            'rainfall': rainfall
        }

    except requests.exceptions.Timeout:
        print("ERROR: The request to the NASA API timed out.")
        return None
    except requests.exceptions.RequestException as e:
        print(f"ERROR: API Request failed. Reason: {e}")
        return None
    except (KeyError, IndexError) as e:
        print(f"ERROR: Failed to parse the JSON response. Check JSON structure. Details: {e}")
        return None



