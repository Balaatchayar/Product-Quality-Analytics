import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.title('Product Quality Analytics')

# Load data and model
data = pd.read_csv('../data/products.csv')
model = joblib.load('quality_model.pkl')

st.subheader('Quality Trends')
fig, ax = plt.subplots()
sns.countplot(x='Supplier', hue='Defective', data=data, ax=ax)
st.pyplot(fig)

st.subheader('Predict Defective Product')
weight = st.number_input('Weight')
size = st.number_input('Size')
machine = st.number_input('MachineID')
supplier = st.number_input('Supplier')

if st.button('Predict'):
    pred = model.predict([[weight, size, machine, supplier]])
    st.write('Defective' if pred[0]==1 else 'Not Defective')
