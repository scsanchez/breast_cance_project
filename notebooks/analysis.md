```python
# ---------------------------------------------------------------
# PROYECTO: Clasificación de tumores de mama (Data Science)
# Autor: Sergio Carrascal
# Descripción: Proyecto de data science sobre el dataset Breast Cancer Wisconsin.
# ---------------------------------------------------------------

# =========================
# 1. CARGA DE LIBRERÍAS
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================
# 2. CARGA DE DATOS
# =========================

df = pd.read_csv('../data/data.csv')
df.head()

# =========================
# 3. EXPLORACIÓN INICIAL
# =========================

df.info()
df.describe()
df['diagnosis'].value_counts()

# Visualización de la distribución de clases
sns.countplot(x='diagnosis', data=df)
plt.title('Distribución de tumores (B/M)')
plt.show()

# =========================
# 4. LIMPIEZA Y PREPROCESAMIENTO
# =========================

# Eliminamos columnas innecesarias
df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')

# Codificamos diagnóstico: B=0, M=1
df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})

# Separación de variables
X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

# Escalado de datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# División train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# =========================
# 5. ANÁLISIS EXPLORATORIO
# =========================

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title('Matriz de correlaciones')
plt.show()

# Distribución de algunas variables
cols_to_plot = ['radius_mean', 'texture_mean', 'area_mean']
df[cols_to_plot].hist(figsize=(10,6))
plt.suptitle('Distribución de variables seleccionadas')
plt.show()

# =========================
# 6. MODELADO
# =========================

# Modelos a comparar
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(kernel='rbf', probability=True)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name}")
    print(classification_report(y_test, y_pred))

# Comparación de resultados
results_df = pd.DataFrame(list(results.items()), columns=['Modelo', 'Accuracy'])
sns.barplot(x='Modelo', y='Accuracy', data=results_df)
plt.title('Comparación de modelos')
plt.show()

# =========================
# 7. INTERPRETACIÓN
# =========================

# Importancia de features en Random Forest
rf = models['Random Forest']
importances = rf.feature_importances_
features = X.columns

imp_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(y='Feature', x='Importance', data=imp_df.head(10))
plt.title('Top 10 variables más importantes')
plt.show()

# =========================
# 8. CONCLUSIONES
# =========================
# Aquí puedes comentar:
# - Qué modelo tuvo mejor rendimiento
# - Qué variables parecen más relevantes
# - Qué implicaciones tiene esto en términos de interpretación biológica
# - Qué posibles limitaciones o mejoras implementarías


from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(LogisticRegression(max_iter=1000), X_scaled, y, cv=5)
print(f"Accuracy medio (CV=5): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")


from sklearn.metrics import ConfusionMatrixDisplay

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap='Blues')
plt.title('Matriz de confusión - Regresión logística')
plt.show()

```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 569 entries, 0 to 568
    Data columns (total 33 columns):
     #   Column                   Non-Null Count  Dtype  
    ---  ------                   --------------  -----  
     0   id                       569 non-null    int64  
     1   diagnosis                569 non-null    object 
     2   radius_mean              569 non-null    float64
     3   texture_mean             569 non-null    float64
     4   perimeter_mean           569 non-null    float64
     5   area_mean                569 non-null    float64
     6   smoothness_mean          569 non-null    float64
     7   compactness_mean         569 non-null    float64
     8   concavity_mean           569 non-null    float64
     9   concave points_mean      569 non-null    float64
     10  symmetry_mean            569 non-null    float64
     11  fractal_dimension_mean   569 non-null    float64
     12  radius_se                569 non-null    float64
     13  texture_se               569 non-null    float64
     14  perimeter_se             569 non-null    float64
     15  area_se                  569 non-null    float64
     16  smoothness_se            569 non-null    float64
     17  compactness_se           569 non-null    float64
     18  concavity_se             569 non-null    float64
     19  concave points_se        569 non-null    float64
     20  symmetry_se              569 non-null    float64
     21  fractal_dimension_se     569 non-null    float64
     22  radius_worst             569 non-null    float64
     23  texture_worst            569 non-null    float64
     24  perimeter_worst          569 non-null    float64
     25  area_worst               569 non-null    float64
     26  smoothness_worst         569 non-null    float64
     27  compactness_worst        569 non-null    float64
     28  concavity_worst          569 non-null    float64
     29  concave points_worst     569 non-null    float64
     30  symmetry_worst           569 non-null    float64
     31  fractal_dimension_worst  569 non-null    float64
     32  Unnamed: 32              0 non-null      float64
    dtypes: float64(31), int64(1), object(1)
    memory usage: 146.8+ KB



    
![png](output_0_1.png)
    



    
![png](output_0_2.png)
    



    
![png](output_0_3.png)
    


    
    Logistic Regression
                  precision    recall  f1-score   support
    
               0       0.97      0.99      0.98        71
               1       0.98      0.95      0.96        43
    
        accuracy                           0.97       114
       macro avg       0.97      0.97      0.97       114
    weighted avg       0.97      0.97      0.97       114
    
    
    Random Forest
                  precision    recall  f1-score   support
    
               0       0.96      0.99      0.97        71
               1       0.98      0.93      0.95        43
    
        accuracy                           0.96       114
       macro avg       0.97      0.96      0.96       114
    weighted avg       0.97      0.96      0.96       114
    
    
    SVM
                  precision    recall  f1-score   support
    
               0       0.97      0.99      0.98        71
               1       0.98      0.95      0.96        43
    
        accuracy                           0.97       114
       macro avg       0.97      0.97      0.97       114
    weighted avg       0.97      0.97      0.97       114
    



    
![png](output_0_5.png)
    



    
![png](output_0_6.png)
    


    Accuracy medio (CV=5): 0.981 ± 0.007



    
![png](output_0_8.png)
    



```python

```


```python

```
