import pickle
from pathlib import Path
from typing import Literal
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

with (Path(__file__).parent/'model.pkl').open('rb') as f:
    artifact=pickle.load(f)
app=FastAPI(title='Titanic fare regression',version='v3.0')

class Passenger(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    Pclass: int=Field(ge=1,le=3)
    Sex: Literal['male','female']
    Age: float | None=Field(default=None,ge=0,le=120)
    SibSp: int=Field(ge=0)
    Parch: int=Field(ge=0)

@app.get('/health')
def health():
    return {'status':'ok'}

@app.post('/predict')
def predict(passenger: Passenger):
    row={k.lower():v for k,v in passenger.model_dump().items()}
    frame=pd.get_dummies(pd.DataFrame([row]),columns=['sex'],dtype=int)
    frame=frame.reindex(columns=artifact['columns'],fill_value=0)
    estimate=float(artifact['model'].predict(frame)[0])
    return {'model_version':'v3.0','variant':'titanic-fare','fare_estimate':round(estimate,2)}
