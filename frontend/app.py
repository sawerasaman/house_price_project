import streamlit as st
import requests

st.title('🏠 House Price Prediction')
api_url = st.text_input('Enter API URL', 'http://localhost:8000')

MedInc = st.number_input('Median Income (10k USD)', 1.0, 15.0, 5.0)
HouseAge = st.number_input('House Age (years)', 1, 52, 10)
AveRooms = st.number_input('Average Rooms', 1.0, 10.0, 5.0)
AveOccup = st.number_input('Average Occupancy', 1.0, 10.0, 3.0)
Latitude = st.number_input('Latitude', 30.0, 45.0, 34.0)
Longitude = st.number_input('Longitude', -125.0, -115.0, -120.0)

if st.button('Predict'):
    data = {
        'MedInc': MedInc, 'HouseAge': HouseAge, 'AveRooms': AveRooms,
        'AveOccup': AveOccup, 'Latitude': Latitude, 'Longitude': Longitude
    }
    try:
        r = requests.post(f'{api_url}/predict', json=data, timeout=10)
        r.raise_for_status()
        st.success(f"Predicted Price (in 100k USD units): {r.json()['predicted_price']:.3f}\nEstimate: ${r.json()['predicted_price']*100000:,.2f}")
    except Exception as e:
        st.error(f'Prediction failed: {e}')
