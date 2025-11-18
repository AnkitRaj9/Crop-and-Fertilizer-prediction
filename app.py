from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
from utils import get_live_weather

app = Flask(__name__)

# --- Load all assets once when the app starts ---
# Fertilizer ML model and encoders (load using joblib)
fertilizer_model = joblib.load('fertilizer_crop_model.joblib')
fertilizer_label_encoder = joblib.load('fertilizer_label_encoder.joblib')
fertilizer_crop_encoder = joblib.load('fertilizer_crop_encoder.joblib')
fertilizer_soil_encoder = joblib.load('fertilizer_soil_encoder.joblib')
# Crop recommendation model, scaler, and label encoder
try:
    loaded_model = joblib.load('crop_model.joblib')
    scaler = joblib.load('scaler.joblib')
    le = joblib.load('label_encoder.joblib')
    soil_df = pd.read_csv('data/regional_soil_profiles.csv')

    coords_df = pd.read_csv('data/location_coordinates.csv')
    print("All model and data files loaded successfully.")
    print("---SOIL DATA EXAMPLE---")
    print(soil_df.head(10))
    print("---COORD DATA EXAMPLE---")
    print(coords_df.head(10))
except FileNotFoundError as e:
    print(f"ERROR: Could not find a required file: {e.filename}")
    exit()

# --- Reusable Prediction Function ---
def make_prediction(input_data):
    columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    df_input = pd.DataFrame([input_data], columns=columns)
    print("make_prediction DataFrame columns:", df_input.columns)
    print("Sample input row:", df_input.values)
    model_input_scaled = scaler.transform(df_input)
    predicted_class = loaded_model.predict(model_input_scaled)
    predicted_crop = le.inverse_transform(predicted_class)[0]
    return predicted_crop





# Build state-region mapping
states_regions = {}
for _, row in coords_df.iterrows():
    state = row['state']
    region = row['region']
    states_regions.setdefault(state, []).append(region)

states = list(states_regions.keys())


# --- Homepage Route ---
@app.route('/')
def home():
    regions = soil_df['region'].unique().tolist()
    return render_template(
        'index.html',
        regions=regions,
        states=states,
        states_regions=states_regions
    )


# --- Route for Location-Based Prediction ---
@app.route('/predict_location', methods=['POST'])
def predict_location():
    selected_state = request.form.get('state_name')


    selected_region = request.form.get('region_name')
    soil_type_text = request.form['soil_type_location']
    moisture = float(request.form['moisture_location'])
    try:
        soil_data = soil_df[soil_df['region'] == selected_region].iloc[0]
        n, p, k, ph = soil_data['N'], soil_data['P'], soil_data['K'], soil_data['ph']
        coords = coords_df[coords_df['region'] == selected_region].iloc[0]
        weather_data = get_live_weather(coords['latitude'], coords['longitude'])
        if weather_data is None:
            return "Error: Could not retrieve live weather data."

        temperature = weather_data['temperature']
        humidity = weather_data['humidity']
        rainfall = weather_data['rainfall']
        input_data = [n, p, k, temperature, humidity, ph, rainfall]
        print("Predicting for region:", selected_region)
        print("Region features (N, P, K, ph):", n, p, k, ph)
        print("Weather features (Temperature, Humidity, Rainfall):", temperature, humidity, rainfall)
        print("Full model input:", input_data)

        predicted_crop = make_prediction(input_data)

# --- ML Fertilizer Recommendation ---
# Handle unseen crop names robustly:
        crop_classes = set(fertilizer_crop_encoder.classes_)
        if predicted_crop not in crop_classes:
         return f"Error: Crop '{predicted_crop}' not supported for fertilizer prediction."

        soil_classes = set(fertilizer_soil_encoder.classes_)
        if soil_type_text not in soil_classes:
         return f"Error: Soil type '{soil_type_text}' not supported."

        encoded_crop = fertilizer_crop_encoder.transform([predicted_crop])[0]
        encoded_soil = fertilizer_soil_encoder.transform([soil_type_text])[0]

        fert_input = [[temperature, humidity, moisture, encoded_soil, encoded_crop, n, p, k]]
        fertilizer_idx = fertilizer_model.predict(fert_input)
        fertilizer_name = fertilizer_label_encoder.inverse_transform(fertilizer_idx)[0]

        regions = soil_df['region'].unique().tolist()
        return render_template(
            'index.html',
            regions=regions,
            states=states,
            states_regions=states_regions,
            recommended_crop=predicted_crop,
            recommended_fertilizer=fertilizer_name
        )
    except (IndexError, KeyError, ValueError) as e:
         return f"Error: Data or input issue for the selected region. Details: {e}"




# --- Route for Manual Input Prediction ---
@app.route('/predict_manual', methods=['POST'])
def predict_manual():
    try:
        # Get all 7 values from the form, converting them to float
        n = float(request.form['n'])
        p = float(request.form['p'])
        k = float(request.form['k'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])
        moisture = float(request.form['moisture'])
        soil_type_text = request.form['soil_type']  # This matches the <select> from HTML


        input_data = [n, p, k, temperature, humidity, ph, rainfall]
        predicted_crop = make_prediction(input_data)
        
        # --- Encode the crop name and soil type for the fertilizer model ---
        encoded_crop = fertilizer_crop_encoder.transform([predicted_crop])[0]
        encoded_soil = fertilizer_soil_encoder.transform([soil_type_text])[0]

# --- Create fertilizer model input (adjust order if your fertilizer model uses a different one) ---
        fert_input = [[temperature, humidity, moisture, encoded_soil, encoded_crop, n, k, p]]

# --- Predict fertilizer using the ML model ---
        fertilizer_idx = fertilizer_model.predict(fert_input)
        fertilizer_name = fertilizer_label_encoder.inverse_transform(fertilizer_idx)[0]

        
        regions = soil_df['region'].unique().tolist()
        
        return render_template(
    'index.html',
    regions=regions,
    states=states,
    states_regions=states_regions,   # <-- MUST include this
    recommended_crop=predicted_crop,
    recommended_fertilizer=fertilizer_name
)



        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲
        # END OF MODIFICATION 4
        # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    except (ValueError, KeyError) as e:
        return f"Error: Invalid input. Please ensure all fields are filled with numbers. Details: {e}"

if __name__ == '__main__':
    app.run(debug=True)
