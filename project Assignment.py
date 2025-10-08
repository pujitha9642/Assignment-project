import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import requests
from geopy.geocoders import Nominatim
import warnings
warnings.filterwarnings('ignore')

# ---------------- Page Config ----------------
st.set_page_config(page_title="Air Quality Predictor",
                   page_icon="🌬️", layout="wide")

# ---------------- CSS Styling ----------------
st.markdown("""
<style>
.main-header { font-size: 3rem; font-weight: bold; text-align: center; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 2rem; }
.metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; color: white; text-align: center; margin: 0.5rem 0; }
.stButton>button { background: #764ba2; color: white; border-radius: 8px; height: 3rem; width: 100%; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

API_KEY = "2295eead43b3a1d27e379d1ea7f68725"

# ---------------- Helper Functions ----------------


def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "#00e400", "😊", "Low risk: Enjoy your usual outdoor activities."
    elif aqi <= 100:
        return "Moderate", "#ffff00", "😐", "Moderate risk: Sensitive individuals should consider limiting prolonged outdoor exertion."
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "#ff7e00", "😷", "High risk for sensitive groups: Limit outdoor activity if you have respiratory conditions."
    elif aqi <= 200:
        return "Unhealthy", "#ff0000", "🤒", "Everyone may experience health effects: Reduce outdoor activities."
    elif aqi <= 300:
        return "Very Unhealthy", "#8f3f97", "☠️", "Health alert: Avoid outdoor activities."
    else:
        return "Hazardous", "#7e0023", "☠️☠️", "Serious health effects: Stay indoors and wear masks if necessary."


def display_air_quality(data, location_name="Location"):
    st.subheader(f"📍 Air Quality & Weather for {location_name}")
    aqi_pred = data.get('aqi', 0)*50  # converting scale 1-5 to 0-250 approx
    category, color, emoji, risk = get_aqi_category(aqi_pred)

    # Metric Cards
    col1, col2, col3 = st.columns(3)
    col1.metric("🌬️ AQI", f"{aqi_pred:.1f}", f"{category} {emoji}")
    col2.metric("🌡️ Temperature", f"{data['Temperature']:.1f}°C")
    col3.metric("💧 Humidity", f"{data['Humidity']:.0f}%")

    # Pollutant Bar Chart
    pollutants = ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']
    values = [data[p] for p in pollutants]
    fig_bar = px.bar(x=pollutants, y=values, color=values, color_continuous_scale='Inferno',
                     labels={'x': 'Pollutants', 'y': 'Concentration'}, title="Pollutant Levels")
    st.plotly_chart(fig_bar, use_container_width=True)

    # Radar Chart
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=values,
        theta=pollutants,
        fill='toself',
        name='Pollutant Levels'
    ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, max(values)*1.2])),
        showlegend=False,
        title="Pollutant Radar"
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Risk & Precautions
    st.markdown(f"### ⚠️ Risk Assessment: {category} {emoji}")
    st.info(f"**Health Precautions:** {risk}")


def get_coordinates(location_name):
    try:
        geolocator = Nominatim(user_agent="air_quality_app")
        location = geolocator.geocode(location_name, timeout=10)
        if location:
            return location.latitude, location.longitude
        return None, None
    except:
        return None, None


def get_air_quality_api(lat, lon):
    try:
        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={API_KEY}"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()['list'][0]
            components = data['components']
            return {
                "PM2.5": components.get('pm2_5', 0),
                "PM10": components.get('pm10', 0),
                "NO2": components.get('no2', 0),
                "CO": components.get('co', 0)/1000,
                "SO2": components.get('so2', 0),
                "O3": components.get('o3', 0),
                "aqi": data['main']['aqi']
            }
        return None
    except:
        return None


def get_weather_api(lat, lon):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            return {
                "Temperature": data['main']['temp'],
                "Humidity": data['main']['humidity'],
                "Pressure": data['main']['pressure'],
                "Wind_Speed": data['wind'].get('speed', 0)
            }
        return None
    except:
        return None


def get_user_location_ip():
    try:
        response = requests.get('http://ip-api.com/json/', timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data['status'] == 'success':
                return {'lat': data['lat'], 'lon': data['lon'], 'city': data['city']}
    except:
        pass
    return {'lat': 28.6139, 'lon': 77.2090, 'city': 'New Delhi'}


def main():

    # ---------------- Main App ----------------
    st.markdown("<h1 class='main-header'>🌬️ Air Quality Predictor</h1>",
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        ["📍 Current Location", "🏙️ Search City", "✏️ Manual Input"])

    # -------- Tab 1: Current Location --------
    with tab1:
        loc = get_user_location_ip()
        air_data = get_air_quality_api(loc['lat'], loc['lon'])
        weather_data = get_weather_api(loc['lat'], loc['lon'])
        if air_data and weather_data:
            data = {**air_data, **weather_data}
            display_air_quality(data, loc['city'])
        else:
            st.error("Failed to fetch data for current location.")

    # -------- Tab 2: Search City --------
    with tab2:
        city_name = st.text_input("Enter city name to check AQI:")
        if st.button("🔍 Get AQI for City"):
            if city_name:
                lat, lon = get_coordinates(city_name)
                if lat and lon:
                    air_data = get_air_quality_api(lat, lon)
                    weather_data = get_weather_api(lat, lon)
                    if air_data and weather_data:
                        data = {**air_data, **weather_data}
                        display_air_quality(data, city_name)
                    else:
                        st.error("Failed to fetch data from API.")
                else:
                    st.error("City not found.")

    # -------- Tab 3: Manual Input --------
    with tab3:
        st.write("Enter Air Quality & Weather Parameters Manually:")
        pm25 = st.number_input("PM2.5 (μg/m³)", 0.0, 500.0, 10.0)
        pm10 = st.number_input("PM10 (μg/m³)", 0.0, 500.0, 20.0)
        no2 = st.number_input("NO2 (μg/m³)", 0.0, 500.0, 15.0)
        co = st.number_input("CO (mg/m³)", 0.0, 10.0, 0.5)
        so2 = st.number_input("SO2 (μg/m³)", 0.0, 500.0, 5.0)
        o3 = st.number_input("O3 (μg/m³)", 0.0, 500.0, 20.0)
        temp = st.number_input("Temperature (°C)", -50.0, 60.0, 25.0)
        hum = st.number_input("Humidity (%)", 0, 100, 60)
        pres = st.number_input("Pressure (hPa)", 800, 1200, 1013)
        wind = st.number_input("Wind Speed (m/s)", 0.0, 50.0, 3.0)

        if st.button("✅ Predict AQI"):
            manual_data = {
                "PM2.5": pm25,
                "PM10": pm10,
                "NO2": no2,
                "CO": co,
                "SO2": so2,
                "O3": o3,
                # approximate AQI
                "aqi": (pm25/12 if pm25 <= 12 else 50 + ((100-50)/(35.4-12))*(pm25-12))/50,
                "Temperature": temp,
                "Humidity": hum,
                "Pressure": pres,
                "Wind_Speed": wind
            }
            display_air_quality(manual_data, "Manual Input")


if __name__ == "__main__":
    main()