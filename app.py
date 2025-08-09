import streamlit as st
import pandas as pd
import joblib

# Penting: Impor kelas-kelas yang diperlukan oleh model
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load model
try:
    # Menggunakan nama file model yang Anda unggah
    model = joblib.load('best_model.pkl')
except FileNotFoundError:
    st.error("Error: The model file 'best_model.pkl' was not found. Please make sure the file exists.")
    st.stop()
except Exception as e:
    st.error(f"An unexpected error occurred while loading the model: {e}")
    st.stop()

# Application title
st.title('Men Shoes Rating Prediction App')

# Sidebar for user inputs
st.sidebar.header('User Input Parameters')

def user_input_features():
    # Asumsi Anda memiliki file CSV untuk mendapatkan opsi
    # Jika tidak, Anda perlu memberikan opsi secara manual
    try:
        data = pd.read_csv('MEN_SHOES.csv')
        brand_options = data['Brand_Name'].unique()
        product_options = data['Product_details'].unique()
    except FileNotFoundError:
        st.warning("Data file 'MEN_SHOES.csv' not found. Using dummy options.")
        brand_options = ['Adidas', 'Nike', 'Puma']
        product_options = ['Running Shoes', 'Casual Shoes']

    brand_name = st.sidebar.selectbox('Brand Name', brand_options)
    product_details = st.sidebar.selectbox('Product Details', product_options)
    how_many_sold = st.sidebar.number_input('How Many Sold', value=0, min_value=0)
    current_price = st.sidebar.number_input('Current Price', value=0.0, min_value=0.0)
    
    data_dict = {
        'Brand_Name': brand_name,
        'Product_details': product_details,
        'How_Many_Sold': how_many_sold,
        'Current_Price': current_price
    }
    features = pd.DataFrame(data_dict, index=[0])
    return features

df = user_input_features()

# Display user inputs
st.subheader('User Input parameters')
st.write(df)

# Make prediction
if st.button('Predict'):
    try:
        prediction = model.predict(df)
        
        # Display prediction
        st.subheader('Prediction')
        st.write(f"The predicted rating is: **{prediction[0]:.2f}**")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")