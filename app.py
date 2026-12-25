
import streamlit as st
import pandas as pd
import joblib

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load("best_model_return.pkl")

model = load_model()

# Konfigurasi halaman
st.set_page_config(
    page_title="E-Commerce Return Prediction",
    page_icon="📦",
    layout="wide"
)

st.title("📦 E-Commerce Return Prediction")
st.write(
    "Aplikasi prediksi untuk memperkirakan kemungkinan "
    "pengembalian pesanan e-commerce menggunakan Random Forest."
)

st.divider()

# Mengambil informasi fitur dari model
preprocessor = model.named_steps["preprocessor"]
encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]

categorical_columns = [
    "customer_city",
    "customer_segment",
    "order_priority",
    "delivery_status",
    "package_size",
    "product_category",
    "order_value_band",
    "payment_method",
    "shipping_method",
    "preferred_contact_channel",
    "origin_zone_code",
    "product_certification"
]

category_options = {
    column: categories.tolist()
    for column, categories in zip(
        categorical_columns,
        encoder.categories_
    )
}

numeric_columns = [
    "product_weight_kg",
    "account_age_months",
    "promised_delivery_days",
    "warehouse_processing_hours",
    "delivery_attempts",
    "order_amount_hike_pct",
    "support_contact_count",
    "locker_distance_km",
    "estimated_monthly_spend_usd"
]

# Form input
with st.form("prediction_form"):

    st.subheader("1. Informasi Pelanggan dan Produk")

    col1, col2 = st.columns(2)

    with col1:
        customer_city = st.selectbox(
            "Customer City",
            category_options["customer_city"]
        )

        customer_segment = st.selectbox(
            "Customer Segment",
            category_options["customer_segment"]
        )

        product_category = st.selectbox(
            "Product Category",
            category_options["product_category"]
        )

        product_weight_kg = st.number_input(
            "Product Weight (kg)",
            min_value=0.0,
            value=1.0
        )

        account_age_months = st.number_input(
            "Account Age (months)",
            min_value=0,
            value=12
        )

    with col2:
        order_value_band = st.selectbox(
            "Order Value Band",
            category_options["order_value_band"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            category_options["payment_method"]
        )

        product_certification = st.selectbox(
            "Product Certification",
            category_options["product_certification"]
        )

        preferred_contact_channel = st.selectbox(
            "Preferred Contact Channel",
            category_options["preferred_contact_channel"]
        )

    st.divider()
    st.subheader("2. Informasi Pengiriman")

    col3, col4 = st.columns(2)

    with col3:
        order_priority = st.selectbox(
            "Order Priority",
            category_options["order_priority"]
        )

        delivery_status = st.selectbox(
            "Delivery Status",
            category_options["delivery_status"]
        )

        package_size = st.selectbox(
            "Package Size",
            category_options["package_size"]
        )

        shipping_method = st.selectbox(
            "Shipping Method",
            category_options["shipping_method"]
        )

        promised_delivery_days = st.number_input(
            "Promised Delivery Days",
            min_value=0,
            value=3
        )

        warehouse_processing_hours = st.number_input(
            "Warehouse Processing Hours",
            min_value=0.0,
            value=12.0
        )

    with col4:
        delivery_attempts = st.number_input(
            "Delivery Attempts",
            min_value=0,
            value=1
        )

        locker_distance_km = st.number_input(
            "Locker Distance (km)",
            min_value=0.0,
            value=1.0
        )

        origin_zone_code = st.selectbox(
            "Origin Zone Code",
            category_options["origin_zone_code"]
        )

        order_amount_hike_pct = st.number_input(
            "Order Amount Hike (%)",
            value=0.0
        )

        support_contact_count = st.number_input(
            "Support Contact Count",
            min_value=0,
            value=0
        )

        estimated_monthly_spend_usd = st.number_input(
            "Estimated Monthly Spend (USD)",
            min_value=0.0,
            value=100.0
        )

    st.divider()
    st.subheader("3. Informasi Tanggal")

    col5, col6 = st.columns(2)

    with col5:
        order_month = st.selectbox(
            "Order Month",
            list(range(1, 13))
        )

    with col6:
        order_day = st.selectbox(
            "Order Day",
            list(range(1, 32))
        )

    submitted = st.form_submit_button(
        "🔍 Prediksi Pengembalian",
        use_container_width=True
    )

# Proses prediksi
if submitted:

    input_data = {
        "customer_city": customer_city,
        "product_weight_kg": product_weight_kg,
        "customer_segment": customer_segment,
        "order_priority": order_priority,
        "delivery_status": delivery_status,
        "package_size": package_size,
        "product_category": product_category,
        "account_age_months": account_age_months,
        "order_value_band": order_value_band,
        "payment_method": payment_method,
        "promised_delivery_days": promised_delivery_days,
        "warehouse_processing_hours": warehouse_processing_hours,
        "shipping_method": shipping_method,
        "delivery_attempts": delivery_attempts,
        "order_amount_hike_pct": order_amount_hike_pct,
        "support_contact_count": support_contact_count,
        "locker_distance_km": locker_distance_km,
        "preferred_contact_channel": preferred_contact_channel,
        "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
        "origin_zone_code": origin_zone_code,
        "product_certification": product_certification,
        "order_month": order_month,
        "order_day": order_day
    }

    feature_order = list(preprocessor.feature_names_in_)

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_order
    )

    try:
        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("📊 Hasil Prediksi")

        if prediction == 1:
            st.error(
                "Prediksi: Pesanan berpotensi mengalami pengembalian."
            )
        else:
            st.success(
                "Prediksi: Pesanan diperkirakan tidak mengalami pengembalian."
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            st.write("Probabilitas prediksi:")

            for label, probability in zip(
                model.classes_,
                probabilities
            ):
                st.write(
                    f"Kelas {label}: {probability * 100:.2f}%"
                )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")
