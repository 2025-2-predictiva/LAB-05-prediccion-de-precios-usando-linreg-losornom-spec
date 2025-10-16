#
# En este dataset se desea pronosticar el precio de vhiculos usados. El dataset
# original contiene las siguientes columnas:
#
# - Car_Name: Nombre del vehiculo.
# - Year: Año de fabricación.
# - Selling_Price: Precio de venta.
# - Present_Price: Precio actual.
# - Driven_Kms: Kilometraje recorrido.
# - Fuel_type: Tipo de combustible.
# - Selling_Type: Tipo de vendedor.
# - Transmission: Tipo de transmisión.
# - Owner: Número de propietarios.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# pronostico están descritos a continuación.
#
#
# Paso 1.
# Preprocese los datos.
# - Cree la columna 'Age' a partir de la columna 'Year'. (Ready)
#   Asuma que el año actual es 2021.
# - Elimine las columnas 'Year' y 'Car_Name'. (Ready)
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Escala las variables numéricas al intervalo [0, 1].
# - Selecciona las K mejores entradas.
# - Ajusta un modelo de regresion lineal.
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use el error medio absoluto
# para medir el desempeño modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas r2, error cuadratico medio, y error absoluto medio
# para los conjuntos de entrenamiento y prueba. Guardelas en el archivo
# files/output/metrics.json. Cada fila del archivo es un diccionario con
# las metricas de un modelo. Este diccionario tiene un campo para indicar
# si es el conjunto de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'metrics', 'dataset': 'train', 'r2': 0.8, 'mse': 0.7, 'mad': 0.9}
# {'type': 'metrics', 'dataset': 'test', 'r2': 0.7, 'mse': 0.6, 'mad': 0.8}
#

# Paso 0: Impotación de las librerias necesarias y los datos

import json
import gzip
import os
import numpy as np
import pandas as pd 
import pickle
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_regression, r_regression, mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


dataTrain0 = pd.read_csv("files/input/train_data.csv.zip",
                        compression="zip")
dataTest0 = pd.read_csv("files/input/test_data.csv.zip",
                        compression="zip")

# Paso 1: Limpieza y preparación de los datos

def debugDataset(Datos):
    Datos = Datos.assign(Age=2021-Datos["Year"]).drop(['Year','Car_Name'], axis=1)
    return Datos

dataTrain = debugDataset(dataTrain0.copy())
dataTest = debugDataset(dataTest0.copy())

# Paso 2: División de los datos en X e y

def DivData(Datos):
    y = Datos["Present_Price"]
    X = Datos.drop(["Present_Price"], axis=1)
    return X, y

x_train, y_train = DivData(dataTrain)
x_test, y_test = DivData(dataTest)


# Paso 3: Creación del pipeline

ContinueScaler = MinMaxScaler()

Variables_Cat = x_train.select_dtypes(include=["object"]).columns.tolist()
Variables_Num = x_train.select_dtypes(exclude=["object"]).columns.tolist()

# ColumnTransformer con pipelines separados
Transformador = ColumnTransformer(
    transformers=[
        ("Categoricas", OneHotEncoder(handle_unknown="ignore", sparse_output=False), Variables_Cat),
        ("Continuas", MinMaxScaler(), Variables_Num)
    ]
)

pipeline = Pipeline(
    steps=[
        ("Processor", Transformador),
        ("Poly", PolynomialFeatures(include_bias=False)),
        ("Selector", SelectKBest()),
        ("Model", TransformedTargetRegressor(regressor=LinearRegression(),transformer=MinMaxScaler()))
    ]
)


# Paso 4: Malla de parámetros y búsqueda con validación cruzada
param_grid  = {
    "Selector__score_func": [f_regression, mutual_info_regression, r_regression],
    "Poly__degree": [1, 2, 3],
    "Selector__k": list(range(1, x_train.shape[1]+1))
    }

gridSearch = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv = 10,
    scoring = "neg_mean_absolute_error",
    )

gridSearch.fit(x_train, y_train)

# Paso 5: Guardado del modelo

output_dir = "files/models/"
ruta = "files/models/model.pkl.gz"

os.makedirs(output_dir, exist_ok=True)

with gzip.open(ruta, 'wb') as f:
    pickle.dump(gridSearch, f)


# PASO 6: Evaluación del modelo

yFitTrain = gridSearch.predict(x_train)
yTrueTrain = y_train
yFitTest = gridSearch.predict(x_test)
yTrueTest = y_test


def calcular_metricas(y_true, y_pred, dataset):
    return {
        "type": "metrics",
        "dataset": dataset,
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mad": float(mean_absolute_error(y_true, y_pred))
    }

metrics = [
    calcular_metricas(y_train, gridSearch.predict(x_train), "train"),
    calcular_metricas(y_test, gridSearch.predict(x_test), "test")
]



os.makedirs("files/output/", exist_ok=True)
with open("files/output/metrics.json", "w", encoding="utf-8") as f:
    for m in metrics:
        json.dump(m, f)
        f.write("\n")



