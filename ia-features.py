import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import numpy as np
from scipy.stats import genextreme, pearson3, norm, expon, gumbel_r
from lmoments3 import distr, stats
import lmoments3
from sklearn.preprocessing import StandardScaler

# Supondo que as 200 planilhas estão em um diretório 'planilhas'
path = r'C:\Users\guilherme.aranha\Desktop\testes\backup\*.xlsx'  # Padrão para pegar todos os arquivos CSV no diretório
all_files = glob.glob(path)

# Lista para armazenar os dataframes de todas as planilhas
dfs = []

# Suponha que você tenha uma função que extraia as features necessárias dos dados
def extract_features(df):
    features = {}

    # A suposição é que você já tem as vazões e períodos de retorno (TR)
    x = df['Vazao']  # Substitua pela coluna correta
    x = x.dropna()
    x = x.astype(float)
    log_x = np.log(x)

    TR = [1.02, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 50, 100, 200, 500, 1000, 5000, 10000]  # Ou defina manualmente os períodos de retorno

    # Calculando as probabilidades associadas
    probabilidade_TR = 1 - (1 / np.array(TR))

    # Calculo de L-moments (usando lmom_ratios do pacote lmoments3.stats)
    lmoments = lmoments3.lmom_ratios(x.values, nmom=3)
    log_lmoments = lmoments3.lmom_ratios(x, nmom=3)

    # Parâmetros para distribuições (Exemplo para Gumbel, Exponencial, etc.)
    features['Gumbel'] = gumbel_r.ppf(probabilidade_TR, loc=lmoments[0], scale=lmoments[1])
    features['Exponencial'] = expon.ppf(probabilidade_TR, loc=lmoments[0], scale=lmoments[1])
    
    # Lognormal: A distribuição lognormal precisa dos L-moments da amostra log-transformada
    log_mean, log_sd = log_lmoments[0], log_lmoments[1]
    features['Lognormal'] = np.exp(norm.ppf(probabilidade_TR, loc=log_mean, scale=log_sd))

    # Pearson III
    par_pearson3 = pearson3.fit(x)
    features['Pearson III'] = pearson3.ppf(probabilidade_TR, *par_pearson3)

    # LogPearson III: A mesma abordagem para os L-moments log-transformados
    par_logpearson3 = pearson3.fit(log_x)
    features['LogPearson III'] = np.exp(pearson3.ppf(probabilidade_TR, *par_logpearson3))

    # GEV (Generalized Extreme Value)
    par_gev = genextreme.fit(x)
    features['GEV'] = genextreme.ppf(probabilidade_TR, *par_gev)
    df_features = pd.DataFrame(features)
    return df_features

count = 0
for filename in all_files:
    count += 1
    try:
        # Carrega cada planilha
        df = pd.read_excel(filename, sheet_name='DadosVazaoDiarios', usecols='A:B')
        df = df.drop(index=0)
        df_classificacao = pd.read_excel(filename, sheet_name='DadosVazaoDiarios', usecols='E', names=['category'])
        # Supondo que cada planilha tenha um campo chamado 'categoria' que indica a equação correta
        if 'category' in df_classificacao.columns:
            df = pd.concat([df, df_classificacao], axis=1)
            df['Data'] = pd.to_datetime(df['Data'], format='%d/%m/%Y')
            df.rename(columns={df.columns[1]: 'Vazao'}, inplace=True)
            
            # Extrair features e adicionar a categoria correspondente
            df_features = extract_features(df)
            df_features['category'] = df_classificacao.iloc[0, 0]  # Adiciona categoria única para a planilha
            dfs.append(df_features)
    except Exception as e:
        print(str(e))

# Combina todos os dataframes em um só
final_df = pd.concat(dfs, ignore_index=True)

# Agora temos os dados de todas as planilhas em 'final_df'
# Substituir valores infinitos por NaNs e preencher NaNs com a média das colunas
X = final_df.drop(columns=['category'])
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.mean(), inplace=True)
X = X.applymap(lambda v: min(v, 1e6) if v > 1e6 else v)


# Vamos supor que 'final_df' tenha as features e uma coluna 'category' com a categoria correta
# Normalizando os dados
scaler = StandardScaler()
X = scaler.fit_transform(X)
y = final_df['category']

# Divide os dados em 100 planilhas para treino e 100 para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)

# Cria e treina o modelo (exemplo com RandomForest)
model = RandomForestClassifier()
model.fit(X_train, y_train)


# Avaliando a importância das features
feature_importances = pd.Series(model.feature_importances_, index=final_df.columns[:-1])
feature_importances = feature_importances.sort_values(ascending=False)

print("Importância das Features:")
print(feature_importances)

# Seleção das features mais importantes (podemos selecionar, por exemplo, as 5 mais importantes)
important_features = feature_importances[feature_importances > 0.01].index
X_train_selected = X_train[:, feature_importances.index.isin(important_features)]
X_test_selected = X_test[:, feature_importances.index.isin(important_features)]

# Treinando o modelo com as features selecionadas
model.fit(X_train_selected, y_train)
y_pred = model.predict(X_test_selected)

# Relatório de classificação
print(classification_report(y_test, y_pred))
