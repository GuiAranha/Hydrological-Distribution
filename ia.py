import pandas as pd
import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import numpy as np
from scipy.stats import genextreme, pearson3, norm, expon, gumbel_r
from lmoments3 import distr, stats
import lmoments3


path = r'C:\Users\guilherme.aranha\Desktop\testes\backup\*.xlsx'  # pegar todos os arquivos CSV no diretório
all_files = glob.glob(path)


dfs = []

# função que extrai as features necessárias dos dados
def extract_features(df):
    features = {}

    # Seleção de vazão
    x = df['Vazao'].dropna().astype(float)
    log_x = np.log(x)

    # Períodos de retorno (TR) e probabilidade associada
    TR = [1.02, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 50, 100, 200, 500, 1000, 5000, 10000]
    probabilidade_TR = 1 - (1 / np.array(TR))

    # L-moments
    lmoments = lmoments3.lmom_ratios(x.values, nmom=3)
    log_lmoments = lmoments3.lmom_ratios(log_x, nmom=3)

    # Distribuições - Parâmetros e quantis para os períodos de retorno
    features['Gumbel'] = gumbel_r.ppf(probabilidade_TR, loc=lmoments[0], scale=lmoments[1])
    features['Exponencial'] = expon.ppf(probabilidade_TR, loc=lmoments[0], scale=lmoments[1])
    features['Lognormal'] = np.exp(norm.ppf(probabilidade_TR, loc=log_lmoments[0], scale=log_lmoments[1]))
    features['Pearson III'] = pearson3.ppf(probabilidade_TR, *pearson3.fit(x))
    features['LogPearson III'] = np.exp(pearson3.ppf(probabilidade_TR, *pearson3.fit(log_x)))
    features['GEV'] = genextreme.ppf(probabilidade_TR, *genextreme.fit(x))

    # Novas estatísticas descritivas
    features['media'] = np.mean(x)
    features['mediana'] = np.median(x)
    features['desvio_padrao'] = np.std(x)
    features['coef_var'] = np.std(x) / np.mean(x)

    # Percentis
    # features['p25'] = np.percentile(x, 25)
    # features['p50'] = np.percentile(x, 50)
    # features['p75'] = np.percentile(x, 75)
    # features['p90'] = np.percentile(x, 90)
    # features['p95'] = np.percentile(x, 95)

    # Assimetria e Curtose
    features['assimetria'] = lmoments[1] / lmoments[0]  # L3/L2
    features['curtose'] = lmoments[2] / lmoments[0]  # L4/L2  # L-moment ratio que representa a curtose

    # Diferença de L-momentos log-transformados (ordens mais altas)
    features['log_lm1'] = log_lmoments[0]
    features['log_lm2'] = log_lmoments[1]
    features['log_lm3'] = log_lmoments[2]

    # Número de picos e valas (rudimentar, baseado em mudanças de sinal na derivada)
    diffs = np.diff(x)
    features['num_picos'] = np.sum((diffs[:-1] > 0) & (diffs[1:] < 0))
    features['num_valas'] = np.sum((diffs[:-1] < 0) & (diffs[1:] > 0))

    # Transformações polinomiais e interações
    features['gumbel_expon'] = features['Gumbel'][10] * features['Exponencial'][10]  # Exemplo: Interação em TR=10
    features['lognorm_pearson3'] = features['Lognormal'][10] * features['Pearson III'][10]

    # Retornar como dataframe para consistência com o fluxo de processamento
    df_features = pd.DataFrame(features)
    return df_features


# Função para carregar a nova planilha e prever a categoria
def prever_categoria(novo_arquivo, modelo):
    # Carregar a nova planilha
    df_novo = pd.read_excel(novo_arquivo, sheet_name='DadosVazaoDiarios', usecols='A:B')
    df_novo = df_novo.drop(index=0)  # Remover a linha indesejada
    df_novo.rename(columns={df_novo.columns[1]: 'Vazao'}, inplace=True)

    # Extrair features da nova planilha
    df_features_novo = extract_features(df_novo)

    # Prever a categoria usando o modelo treinado
    categoria_prevista = modelo.predict(df_features_novo)

    return categoria_prevista


count = 0
for filename in all_files:
    count += 1
    try:
        # Carrega cada planilha
        df = pd.read_excel(filename, sheet_name='DadosVazaoDiarios', usecols='A:B')
        df = df.drop(index=0)
        df_classificacao = pd.read_excel(filename, sheet_name='DadosVazaoDiarios', usecols='E', names=['category'])
        # campo 'categoria' que indica a equação correta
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

# Combinar dfs
final_df = pd.concat(dfs, ignore_index=True)


X = final_df.drop(columns=['category'])  # As features
y = final_df['category']  # As categorias

# Substituir valores infinitos por NaNs e preencher NaNs com a média das colunas
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(X.mean(), inplace=True)
X = X.applymap(lambda v: min(v, 1e6) if v > 1e6 else v)
# 100 planilhas para treino e 100 para teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Cria e treina o modelo (exemplo com RandomForest)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Faz previsões nos dados de teste
y_pred = model.predict(X_test)

# Avalia o modelo
print(classification_report(y_test, y_pred))


# Exemplo de uso
novo_arquivo = r'C:\Users\guilherme.aranha\Desktop\testes\60150000 consulta_fluviometricas.xlsx'
novo_arquivo2 = r'C:\Users\guilherme.aranha\Desktop\testes\60020000 consulta_fluviometricas.xlsx'
categoria = prever_categoria(novo_arquivo, model)
print(f"A categoria prevista para a nova planilha é: {categoria[0]}") 
categoria1 = prever_categoria(novo_arquivo2, model)
print(f"A categoria prevista para a nova planilha é: {categoria1[0]}") 
