import joblib

model = joblib.load("best_model_return.pkl")

preprocessor = model.named_steps["preprocessor"]
encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]

categorical_columns = [
    'customer_city',
    'customer_segment',
    'order_priority',
    'delivery_status',
    'package_size',
    'product_category',
    'order_value_band',
    'payment_method',
    'shipping_method',
    'preferred_contact_channel',
    'origin_zone_code',
    'product_certification'
]

for column, categories in zip(categorical_columns, encoder.categories_):
    print(f"\n{column}:")
    print(categories.tolist())