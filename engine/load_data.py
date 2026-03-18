import pandas as pd

def arquivo_bruto (url = r'Data\raw\insurance.csv'):
    df_bruto = pd.read_csv(url, na_values= [' ?', '?', ' ? ', ''], 
                           skipinitialspace= True)
    return df_bruto

