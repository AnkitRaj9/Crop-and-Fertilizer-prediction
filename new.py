import pandas as pd
import joblib

scaler = joblib.load('scaler.joblib')
model = joblib.load('crop_model.joblib')
le = joblib.load('label_encoder.joblib')

# Use a location input example from your Flask printout:
input_data = [770.65, 76.78, 198.8, -1.91, 39.23, 6.14, 220.0]
columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
df_input = pd.DataFrame([input_data], columns=columns)
scaled_input = scaler.transform(df_input)
pred = model.predict(scaled_input)
print("Predicted crop:", le.inverse_transform(pred)[0])