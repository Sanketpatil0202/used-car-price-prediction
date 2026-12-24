import pandas as pd

def data_loader(path):
    data=pd.read_csv(path)
    return data