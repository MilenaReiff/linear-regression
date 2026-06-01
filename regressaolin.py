# ==========================================================
# REGRESSÃO LINEAR SIMPLES - MEDICAL CHARGES
# ==========================================================

# Importação das bibliotecas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

# ==========================================================
# 1. CARREGAMENTO DOS DADOS
# ==========================================================

df = pd.read_csv("medical-charges.csv")

print("Primeiras linhas:")
print(df.head())

# ==========================================================
# 2. VERIFICAÇÃO DE VALORES FALTANTES
# ==========================================================

print("\nValores faltantes:")
print(df.isnull().sum())

# Não existem valores faltantes nesta base.

# ==========================================================
# 3. ESCOLHA DAS VARIÁVEIS
# ==========================================================

# Variável independente
X = df[['age']]

# Variável dependente
y = df['charges']

# ==========================================================
# 4. NORMALIZAÇÃO
# ==========================================================

scaler = MinMaxScaler()

X_normalizado = scaler.fit_transform(X)

# ==========================================================
# 5. DIVISÃO TREINO E TESTE
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_normalizado,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================================
# 6. TREINAMENTO DO MODELO
# ==========================================================

modelo = LinearRegression()

modelo.fit(X_train, y_train)

# ==========================================================
# 7. PREVISÕES
# ==========================================================

y_pred = modelo.predict(X_test)

# ==========================================================
# 8. CÁLCULO DO RMSE
# ==========================================================

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nRMSE:", rmse)

# ==========================================================
# 9. VISUALIZAÇÃO
# ==========================================================

plt.figure(figsize=(10,6))

plt.scatter(
    X_test,
    y_test,
    color='blue',
    label='Dados reais'
)

plt.plot(
    X_test,
    y_pred,
    color='red',
    linewidth=2,
    label='Reta de regressão'
)

plt.title('Regressão Linear Simples')
plt.xlabel('Idade (normalizada)')
plt.ylabel('Custos Médicos')
plt.legend()

plt.show()

# ==========================================================
# 10. COEFICIENTES
# ==========================================================

print("\nIntercepto:", modelo.intercept_)
print("Coeficiente Angular:", modelo.coef_[0])