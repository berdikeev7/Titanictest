from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import  BaseModel

model = joblib.load('model_titanic.pkl')
scaler = joblib.load('scaler_titanic.pkl')

titanic_app = FastAPI()

class TitanicSchema(BaseModel):
    Pclass: int
    Sex: str
    Age: int
    Fare: float
    FamilySize: int
    Embarked: str


@titanic_app.post("/predict")
async def titanic_predict(titanic: TitanicSchema):
    titanic_data = titanic.model_dump()

    new_gender = titanic_data.pop('Sex')
    gender_1_0 =[
        1 if new_gender == 'female' else 0,
    ]

    new_embarked = titanic_data.pop('Embarked')
    embarked_1_0 =[
        1 if new_embarked == 'Q' else 0,
        1 if new_embarked == 'S' else 0,
    ]

    data = list(titanic_data.values()) + embarked_1_0 + gender_1_0
    scaled_data = scaler.transform([data])
    pred = model.predict(scaled_data)[0]
    pred_label = {1: 'Alive', 0: 'No Alive'}
    return {'Person':pred_label[pred]}



if __name__ == '__main__':
    uvicorn.run(titanic_app, host='127.0.0.1', port=8011)
