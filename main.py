import os
import warnings
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, PydanticDeprecatedSince20

from ml.data import apply_label, process_data
from ml.model import inference, load_model

# because my CLI is filled with dep. warnings for that `..., example=` below
warnings.filterwarnings("ignore", category=PydanticDeprecatedSince20)

# DO NOT MODIFY
class Data(BaseModel):
    age: int = Field(..., example=37)
    workclass: str = Field(..., example="Private")
    fnlgt: int = Field(..., example=178356)
    education: str = Field(..., example="HS-grad")
    education_num: int = Field(..., example=10, alias="education-num")
    marital_status: str = Field(
        ..., example="Married-civ-spouse", alias="marital-status"
    )
    occupation: str = Field(..., example="Prof-specialty")
    relationship: str = Field(..., example="Husband")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., example=0, alias="capital-gain")
    capital_loss: int = Field(..., example=0, alias="capital-loss")
    hours_per_week: int = Field(..., example=40, alias="hours-per-week")
    native_country: str = Field(..., example="United-States", alias="native-country")


# load saved model and encoder
project_path = Path(
    os.environ.get(
        "PROJECT_PATH",
        '~/Documents/WGU/d501_ML-devops/Deploying-a-Scalable-ML-Pipeline-with-FastAPI'
    )
).expanduser()
model_path = os.path.join(project_path, "model", "model.pkl")
encoder_path = os.path.join(project_path, "model", "encoder.pkl")


path = 'model/encoder.pkl'
encoder = load_model(encoder_path)

path = 'model/model.pkl'
model = load_model(model_path)

app = FastAPI()


@app.get("/")
async def get_root():
    """ welcome message """
    return "hello!"


@app.post("/data/")
async def post_inference(data: Data):
    """ model inference on /data/ endpoint """
    # DO NOT MODIFY: turn the Pydantic model into a dict.
    data_dict = data.dict()
    # DO NOT MODIFY: clean up the dict to turn it into a Pandas DataFrame.
    # The data has names with hyphens and Python does not allow those as variable names.
    # Here it uses the functionality of FastAPI/Pydantic/etc to deal with this.
    data = {k.replace("_", "-"): [v] for k, v in data_dict.items()}
    data = pd.DataFrame.from_dict(data)

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]

    data_processed, _, _, _ = process_data(
        X=data,
        categorical_features=cat_features,
        label=None,
        training=False,
        encoder=encoder,
    )

    _inference = model.inference(data_processed)
    return {"result": apply_label(_inference)}
