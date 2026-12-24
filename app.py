import streamlit as st
import requests

st.set_page_config(
    page_title="Car Price Estimator",
    page_icon="🚗",
    layout="wide"
    
)

st.title("🚗 AI-Powered Car Price Estimator")
st.info("Powered by Random Forest and FastAPI")
st.caption("Estimate a vehicle's historical selling price using machine learning.")
st.divider()

with st.form("car_prediction_form"):

    st.subheader("Vehicle Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        name = st.text_input(
            "Car Name", value="Maruti Swift VXI"
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=1980,
            max_value=2020,
            value=2016
        )

    with col2:
        fuel = st.selectbox(
            "Fuel Type",
            ["Petrol", "Diesel", "CNG", "LPG"]
        )

        transmission = st.selectbox(
            "Transmission", ["Manual", "Automatic"]
        )

    with col3:
        km_driven = st.number_input(
            "Kilometres Driven",
            min_value=0,
            value=50000,
            step=1000
        )

        seats = st.number_input(
            "Seats", min_value=2, max_value=10, value=5
        )

    st.divider()
    st.subheader("Engine & Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        engine = st.number_input(
            "Engine Capacity (CC)", min_value=1, value=1197
        )

        max_power = st.number_input(
            "Max Power (bhp)", min_value=0.1, value=83.0
        )

    with col2:
        mileage = st.number_input(
            "Mileage", min_value=0.1, value=20.4
        )

        mileage_unit = st.selectbox(
            "Mileage Unit", ["kmpl", "km/kg"]
        )

    with col3:
        torque = st.number_input(
            "Torque (Nm)", min_value=0.1, value=115.0
        )

    st.divider()
    st.subheader("Ownership Details")

    col1, col2 = st.columns(2)

    with col1:
        owner = st.selectbox(
            "Ownership",
            ["First Owner", "Second Owner", "Third Owner",
             "Fourth & Above Owner", "Test Drive Car"]
        )

    with col2:
        seller_type = st.selectbox(
            "Seller Type",
            ["Individual", "Dealer", "Trustmark Dealer"]
        )

    submitted = st.form_submit_button(
        "Predict Car Price",
        type="primary",
        use_container_width=True
    )


if submitted:

    data = {
        "name": name,
        "year": year,
        "km_driven": km_driven,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "engine": f"{engine} CC",
        "mileage": f"{mileage} {mileage_unit}",
        "max_power": f"{max_power} bhp",
        "torque": f"{torque} Nm",
        "seats": seats
    }

    if not name.strip():
        st.warning("Please enter a car name.")

    else:
        try:
            with st.spinner("Estimating car price..."):
                response = requests.post(
                    "http://127.0.0.1:8000/predict",
                    json=data,
                    timeout=10
                )

            if response.status_code == 200:
                price = response.json()["predicted_price"]

                st.divider()
                st.metric(
                    "Estimated Selling Price",
                    f"₹{price:,.2f}"
                )

                st.caption(
                    "Estimate based on historical market data, "
                    "not current market prices."
                )

            else:
                st.error(f"API Error: {response.status_code}")

        except requests.exceptions.RequestException:
            st.error("Unable to connect to the FastAPI server.")