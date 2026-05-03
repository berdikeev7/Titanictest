import streamlit as st
import requests


api_url = 'http://127.0.0.1:8011/predict'

st.title('Titanic')
Pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
Sex = st.selectbox("Sex", ["male", "female"])
Age = st.number_input("Age", min_value=0, max_value=100, value=22)
Fare = st.number_input("Fare", min_value=0.0, value=7.25)
FamilySize = st.number_input("FamilySize", min_value=0, value=1)
Embarked = st.selectbox("Embarked", ["S", "C", "Q"])
SibSp = st.number_input("SibSp", min_value=0, value=0)

titanic_data = {
    'Pclass': Pclass,
    'Sex': Sex,
    'Age': Age,
    'Fare': Fare,
    'FamilySize': FamilySize,
    'Embarked': Embarked,
    'SibSp': SibSp,
}

if st.button('Predict'):
    try:
        answer = requests.post(api_url, json=titanic_data, timeout=10)
        if answer.status_code == 200:
            result = answer.json()
            st.success(f"Alive: {result.get('Not Alive')}")
        else:
            st.error(f'Ошибка: {answer.status_code}')
    except requests.exceptions.RequestException:
        st.error('Ошибка подключения к API')
