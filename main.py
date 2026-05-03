from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

model = joblib.load('model_titanic.pkl')
scaler = joblib.load('scaler_titanic.pkl')

app = FastAPI()


class TitanicSchema(BaseModel):
    Pclass: int
    Sex: str
    Age: float
    Fare: float
    FamilySize: int
    Embarked: str
    SibSp: int


@app.post("/predict")
async def titanic_predict(titanic: TitanicSchema):
    sex = 1 if titanic.Sex == "male" else 0

    embarked_map = {"S": 0, "C": 1, "Q": 2}
    embarked = embarked_map[titanic.Embarked]

    data = [
        titanic.Pclass,
        sex,
        titanic.Age,
        titanic.Fare,
        titanic.FamilySize,
        embarked,
        titanic.SibSp
    ]

    print("FEATURE COUNT:", len(data))  # DEBUG

    scaled_data = scaler.transform([data])
    pred = model.predict(scaled_data)[0]

    return {
        "Person": "Alive" if pred == 1 else "Not Alive"
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8011)