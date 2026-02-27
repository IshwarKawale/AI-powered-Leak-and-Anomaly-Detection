import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from collections import deque
import folium
from streamlit_folium import st_folium
import time
st.set_page_config(page_title="Smart Water Monitoring", layout="wide")
st.title("🚰 AI-Powered Smart Water Pipeline Monitoring System  (Amravati AMC)")
model=joblib.load("anomaly_model.pkl")
scaler=joblib.load("scaler.pkl")
if "run" not in st.session_state:
    st.session_state.run=False
if "flow" not in st.session_state:
    st.session_state.flow=deque(maxlen=50)
    st.session_state.pressure=deque(maxlen=50)
    st.session_state.acoustic=deque(maxlen=50)
if "map_key" not in st.session_state:
    st.session_state.map_key=0
c1, c2=st.columns(2)
if c1.button("▶️ Start Monitoring"):
    st.session_state.run = True
if c2.button("⏹ Stop Monitoring"):
    st.session_state.run = False
zones=["Zone_A", "Zone_B", "Zone_C", "Zone_D"]
zone_map_model={
    "Zone_A": "zone_Zone_1",
    "Zone_B": "zone_Zone_2",
    "Zone_C": "zone_Zone_3",
    "Zone_D": "zone_Zone_4"
}
zone_coordinates={
    "Zone_A": [20.9374, 77.7796],  
    "Zone_B": [20.9455, 77.7705],  
    "Zone_C": [20.9302, 77.7921],  
    "Zone_D": [20.9220, 77.7810]  
}
NORMAL_FLOW=100
NORMAL_PRESSURE=55
model_features=[
    'flow', 'pressure', 'acoustic',
    'zone_Zone_1', 'zone_Zone_2', 'zone_Zone_3', 'zone_Zone_4',
    'flow_ma', 'pressure_drop_rate', 'acoustic_change', 'flow_pressure_ratio'
]
def get_severity(flow, pressure):
    score = (NORMAL_FLOW - flow) + (NORMAL_PRESSURE - pressure)
    if score < 5:
        return "🟢 LOW", "green"
    elif score < 15:
        return "🟡 MEDIUM", "orange"
    else:
        return "🔴 HIGH", "red"

def estimate_water_loss(flow):
    return round(abs(NORMAL_FLOW - flow), 2)
def generate_live_data():
    zone = np.random.choice(zones)
    flow = np.random.normal(100, 5)
    pressure = np.random.normal(55, 3)
    acoustic = np.random.normal(25, 2)
    if np.random.rand() < 0.2:
        pressure *= np.random.uniform(0.4, 0.6)  
        flow *= np.random.uniform(1.3, 1.6)      
        acoustic *= np.random.uniform(1.5, 2.0)  
    df = pd.DataFrame([[flow, pressure, acoustic]],
                      columns=["flow", "pressure", "acoustic"])
    return df, zone, flow, pressure, acoustic
if st.session_state.run:
    data, zone, flow, pressure, acoustic = generate_live_data()
    data["flow_ma"] = data["flow"]
    data["pressure_drop_rate"] = 0
    data["acoustic_change"] = 0
    data["flow_pressure_ratio"] = data["flow"] / data["pressure"]
    data[zone_map_model[zone]] = 1
    for col in model_features:
        if col not in data:
            data[col] = 0
    data = data[model_features]
    scaled = scaler.transform(data)
    prediction = model.predict(scaled)
    st.session_state.flow.append(flow)
    st.session_state.pressure.append(pressure)
    st.session_state.acoustic.append(acoustic)
    left, right = st.columns([2, 1])
    with left:
        st.info(f"📍 Monitoring Zone: {zone} (Amravati Municipal Corporation)")
        chart_data = pd.DataFrame({
            "Flow": st.session_state.flow,
            "Pressure": st.session_state.pressure,
            "Vibration": st.session_state.acoustic
        })
        c1, c2, c3 = st.columns(3)
        c1.subheader("Flow Rate")
        c1.plotly_chart(px.line(chart_data, y="Flow"), use_container_width=True)
        c2.subheader("Pressure")
        c2.plotly_chart(px.line(chart_data, y="Pressure"), use_container_width=True)
        c3.subheader("Vibration")
        c3.plotly_chart(px.line(chart_data, y="Vibration"), use_container_width=True)
    leak_detected = prediction[0] == -1
    if leak_detected:
        severity, color = get_severity(flow, pressure)
        water_loss = estimate_water_loss(flow)
        with left:
            st.error(f"🚨 Leak detected in {zone}")
            st.markdown(f"### Severity Level: {severity}")
            st.markdown(f"### 💧 Estimated Water Loss: {water_loss} L/min")
        with right:
            st.subheader("🗺 Leak Location - Amravati AMC")
            m = folium.Map(
                location=zone_coordinates[zone],
                zoom_start=14
            )
            folium.Marker(
                location=zone_coordinates[zone],
                popup=f"🚨 Leak in {zone} - Amravati Municipal Corporation ({severity})",
                icon=folium.Icon(color=color),
            ).add_to(m)
            st.session_state.map_key += 1
            st_folium(
                m,
                width=450,
                height=450,
                key=f"amc_map_{st.session_state.map_key}"
            )
    else:
        with left:
            st.success("✅ System Normal — No Leak Detected")

        with right:
            st.info("🗺 Map will appear when a leak is detected")

    time.sleep(3)
    st.rerun()
else:
    st.warning("⏹ Monitoring stopped. Click 'Start Monitoring' to begin.")