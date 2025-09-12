import streamlit as st
import pandas as pd
import joblib
import gdown

# -------------------------------
# Download model files from Google Drive
# -------------------------------
pipeline_url = "https://drive.google.com/uc?id=1pt1cBg0N-5ROrGEyFkVkU9IPgwzKeHeN"
encoder_url = "https://drive.google.com/uc?id=1hiPRk9KxHbzqrd1qSFLEq2-d-lYibl3E"

pipeline_file = "severity_pipeline.pkl"
encoder_file = "target_label_encoder.joblib"

gdown.download(pipeline_url, pipeline_file, quiet=False)
gdown.download(encoder_url, encoder_file, quiet=False)

# -------------------------------
# Load trained pipeline & encoder
# -------------------------------
pipeline = joblib.load(pipeline_file)
label_encoder = joblib.load(encoder_file)

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="SkyRisk - Aircraft Severity Predictor", layout="wide")
st.title("SkyRisk - Aircraft Accident Severity Predictor")
st.markdown(
    "Enter your flight details below to estimate the **risk severity class**. "
    "Fields are grouped for easier input."
)

# -------------------------------
# Input form
# -------------------------------
with st.form("flight_form"):
    col1, col2 = st.columns(2)

    with col1:
        aircraft_category = st.selectbox("Aircraft Category", [
            "fixed wing single engine", "fixed wing multi engine",
            "rotorcraft", "weight-shift-control", "glider", "balloon", "other"
        ])
        make = st.text_input("Aircraft Make", "cessna")
        model = st.text_input("Aircraft Model", "172m")
        amateur_built = st.selectbox("Amateur Built", ["Yes", "No"])
        num_engines = st.number_input("Number Of Engines", min_value=1, max_value=8, value=1)
        engine_type = st.selectbox("Engine Type", [
            "reciprocating", "turbo fan", "turbo prop", "turbo shaft", "electric", "unknown"
        ])
        schedule = st.selectbox("Schedule", ["UNK", "Non-scheduled", "Scheduled"])
        purpose = st.selectbox("Purpose Of Flight", ["Personal", "Instructional", "Business", "Other"])

    with col2:
        weather = st.selectbox("Weather Condition", ["VMC", "IMC", "UNK"])
        phase = st.selectbox("Broad Phase Of Flight", [
            "Takeoff", "Landing", "Cruise", "Approach", "Climb", "Descent",
            "Taxi", "Maneuvering", "Standing", "Go-around", "Other", "Unknown"
        ])
        season = st.selectbox("Season", ["Winter", "Spring", "Summer", "Fall"])
        year = st.number_input("Event Year", min_value=1950, max_value=2030, value=2023)
        month = st.number_input("Event Month", min_value=1, max_value=12, value=7)
        day = st.number_input("Event Day", min_value=1, max_value=31, value=15)
        seats = st.number_input("Number Of Seats", min_value=1, max_value=800, value=4)
        persons = st.number_input("Total Persons Onboard", min_value=1, max_value=1000, value=4)

    submit = st.form_submit_button("Predict Severity")

# -------------------------------
# Prediction & display
# -------------------------------
if submit:
    # Prepare input
    input_dict = {
        "Aircraft Category": aircraft_category,
        "Make": make,
        "Model": model,
        "Amateur Built": amateur_built,
        "Number Of Engines": num_engines,
        "Engine Type": engine_type,
        "Schedule": schedule,
        "Purpose Of Flight": purpose,
        "Weather Condition": weather,
        "Broad Phase Of Flight": phase,
        "Season": season,
        "Event Year": year,
        "Event Month": month,
        "Event Day": day,
        "Number Of Seats": seats,
        "Total Person": persons
    }
    input_df = pd.DataFrame([input_dict])

    # Predict probabilities
    probs_arr = pipeline.predict_proba(input_df)[0]
    probabilities = {label_encoder.inverse_transform([i])[0]: float(probs_arr[i]) for i in range(len(probs_arr))}
    
    # Model prediction (highest probability)
    pred_idx = pipeline.predict(input_df)[0]
    prediction = label_encoder.inverse_transform([pred_idx])[0]

    # High risk note
    high_prob = probabilities.get("High", 0)
    risk_note = f"⚠️ High risk probability detected ({high_prob:.2f})" if high_prob > 0.25 else ""

    # -------------------------------
    # Show Boarding Pass Image based on Prediction
    # -------------------------------
    if "High" in prediction:
        img_file = "High Risk.png"
    elif "Medium" in prediction:
        img_file = "Medium Risk.png"
    else:
        img_file = "Low Risk.png"

    st.image(img_file, use_container_width=True)

    # Show Prediction & Probabilities
    st.subheader("✅ Prediction Result")
    st.markdown(f"<h2 style='color: #d62728;'>{prediction}</h2>", unsafe_allow_html=True)
    if risk_note:
        st.warning(risk_note)

    st.subheader("📊 Class Probabilities")
    for cls, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True):
        st.progress(prob)
        st.write(f"**{cls}** → {prob:.2f}")

