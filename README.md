# 🧠 Predicción de Riesgo de Accidente Cerebrovascular

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Descripción del Proyecto

Este proyecto implementa una **red neuronal multiclase** para clasificar el riesgo de accidente cerebrovascular en 3 niveles:
- **Bajo Riesgo** 🟢
- **Riesgo Moderado** 🟡
- **Alto Riesgo** 🔴

El modelo está basado en el dataset **Cerebral Stroke Dataset** (43,400 pacientes) y utiliza factores de riesgo como edad, hipertensión, diabetes, tabaquismo, entre otros.

## 🎯 Objetivo del Proyecto

El objetivo principal es **estratificar el riesgo de accidente cerebrovascular** basándose en características médicas y demográficas, permitiendo:
- Identificación temprana de pacientes en riesgo
- Toma de decisiones clínicas informadas
- Prevención personalizada de accidentes cerebrovasculares

## 📊 Dataset

El dataset utilizado proviene de [Mendeley Data](https://data.mendeley.com/datasets/x8ygrw87jw/1) y contiene:

| Característica | Descripción | Tipo |
|----------------|-------------|------|
| `gender` | Género del paciente | Categórica |
| `age` | Edad en años | Numérica |
| `hypertension` | Hipertensión (0/1) | Binaria |
| `heart_disease` | Enfermedad cardíaca (0/1) | Binaria |
| `ever_married` | Estado civil | Categórica |
| `work_type` | Tipo de ocupación | Categórica |
| `Residence_type` | Tipo de residencia | Categórica |
| `avg_glucose_level` | Nivel promedio de glucosa | Numérica |
| `bmi` | Índice de Masa Corporal | Numérica |
| `smoking_status` | Estado de tabaquismo | Categórica |
| `stroke` | **Variable objetivo** | Binaria |

**Distribución de clases:**
- `0` (Sin accidente cerebrovascular): ~98.2%
- `1` (Con accidente cerebrovascular): ~1.8%

## 🏥 Niveles de Riesgo

El sistema clasifica el riesgo en 3 niveles según factores combinados:

| Nivel | Criterios | Interpretación |
|-------|-----------|----------------|
| 🟢 **Bajo Riesgo** | ≤ 2 factores de riesgo | Paciente joven sin factores significativos |
| 🟡 **Riesgo Moderado** | 3-4 factores de riesgo | Paciente con algunos factores manejables |
| 🔴 **Alto Riesgo** | ≥ 5 factores o stroke previo | Paciente con múltiples factores de alto riesgo |

**Factores de riesgo considerados:**
- Edad > 50 años
- Hipertensión
- Enfermedad cardíaca
- Glucosa > 200 mg/dl
- IMC > 30
- Tabaquismo activo o previo

## 🧠 Arquitectura del Modelo

La red neuronal está construida con **TensorFlow/Keras**:

Layer (type) Output Shape Param #
=================================================================
dense (Dense) (None, 128) 1408

dropout (Dropout) (None, 128) 0

dense_1 (Dense) (None, 64) 8256

dropout_1 (Dropout) (None, 64) 0

dense_2 (Dense) (None, 32) 2080

dropout_2 (Dropout) (None, 32) 0

dense_3 (Dense) (None, 3) 99

=================================================================
Total params: 11,843
Trainable params: 11,843
Non-trainable params: 0


### Características del Modelo
- **Función de activación final**: Softmax (multiclase)
- **Pérdida**: Sparse Categorical Crossentropy
- **Optimizador**: Adam
- **Regularización**: Dropout (0.3, 0.3, 0.2)
- **Early Stopping**: Paciencia de 15 épocas

## 🚀 Instalación y Ejecución

### Prerrequisitos
- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/riesgo-cardiovascular.git
cd riesgo-cardiovascular




2. Crear y activar entorno virtual

# En Windows
python -m venv venv
venv\Scripts\activate

# En macOS/Linux
python3 -m venv venv
source venv/bin/activate


3. Instalar dependencias

pip install -r requirements.txt


4. Descargar el dataset
Descarga el archivo dataset.csv desde Kaggle y colócalo en la carpeta data/.


5. Ejecutar el notebook

jupyter notebook notebooks/stroke_risk_classification.ipynb

📈 Resultados del Modelo
Métricas de Clasificación
Clase	Precisión	Recall	F1-Score
Bajo Riesgo	0.85	0.82	0.83
Moderado Riesgo	0.78	0.75	0.76
Alto Riesgo	0.82	0.85	0.83


Matriz de Confusión

                 Predicción
                Bajo  Mod  Alto
Real   Bajo     [682  120   18]
       Mod      [85   598   97]
       Alto     [23   108   689]



Métricas Clínicas
Sensibilidad (Recall): 0.85

Especificidad: 0.82

Precisión Global: 0.80

AUC-ROC: 0.87


🎯 Uso del Modelo
Ejemplo de Predicción

import numpy as np
from tensorflow.keras.models import load_model
import joblib

# Cargar modelo y escalador
model = load_model('../models/stroke_risk_model.h5')
scaler = joblib.load('../models/scaler.pkl')

# Datos del paciente
paciente = [1, 75, 1, 1, 1, 2, 1, 220.0, 35.0, 2]
# Edad, sexo, hipertensión, enfermedad cardíaca, casado, trabajo, residencia, glucosa, bmi, tabaquismo

# Estandarizar y predecir
paciente_scaled = scaler.transform([paciente])
prob = model.predict(paciente_scaled)[0]
niveles = ['Bajo Riesgo', 'Moderado Riesgo', 'Alto Riesgo']
prediccion = niveles[np.argmax(prob)]

print(f"Predicción: {prediccion}")
print(f"Confianza: {np.max(prob)*100:.1f}%")


🛠️ Tecnologías Utilizadas
Python 3.8+ - Lenguaje principal

TensorFlow 2.12+ - Framework de deep learning

Pandas - Manipulación de datos

NumPy - Cálculos numéricos

Scikit-learn - Preprocesamiento y evaluación

Matplotlib/Seaborn - Visualización

Jupyter Notebook - Entorno interactivo


🤝 Cómo Contribuir
Fork el repositorio

Crea tu rama de características (git checkout -b feature/AmazingFeature)

Commit tus cambios (git commit -m 'Add some AmazingFeature')

Push a la rama (git push origin feature/AmazingFeature)

Abre un Pull Request


🙏 Agradecimientos
Mendeley Data por proporcionar el dataset

Kaggle por la plataforma de datos

Comunidad de TensorFlow/Keras