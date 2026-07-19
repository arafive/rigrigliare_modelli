
import os
import time
import dask
import cfgrib

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from datetime import timedelta
from scipy.interpolate import griddata
from scipy.ndimage import map_coordinates

def f_dataframe_ds_variabili(lista_ds):
    """Ritorna il dataframe che lega dataset alle variabili.
    
    Parameters
    ----------
    lista_ds : list
        Lista che contiene i vari dataset.

    Returns
    -------
    df_attributi : pandas.core.frame.DataFrame
        Il dataframe che contiene gli attributi, oltre
        all'indice del dataset che contiene quella variabile.

    """
    df_attrs = pd.DataFrame()
    
    for i, ds in enumerate(lista_ds):
        for v in [x for x in ds.data_vars]:
            df_attrs = pd.concat([df_attrs, pd.DataFrame({**{'id_ds': i}, **ds[v].attrs}, index=[v])])
            
    ### Elimino le colonne i cui valori sono comuni a tutte le righe
    for i in df_attrs:
        if len(set(df_attrs[i].tolist())) == 1:
            df_attrs = df_attrs.drop(columns=[i])
    
    df_attrs = df_attrs.drop(columns=['long_name']) # doppione di 'GRIB_name'
    df_attrs = df_attrs.drop(columns=['standard_name']) # doppione di 'GRIB_cfName'
    df_attrs = df_attrs.drop(columns=['GRIB_cfName']) # non ha importanza, sono quasi tutti 'unknown'
    df_attrs = df_attrs.drop(columns=['units']) # doppione di 'GRIB_units'
    df_attrs = df_attrs.drop(columns=['GRIB_shortName', 'GRIB_cfVarName']) # doppioni dell'index
    
    if 'GRIB_dataType' not in df_attrs:
        df_attrs['GRIB_dataType'] = 'fc' # Nei grib più recenti 'an' e 'fc' sono uniti

    return df_attrs


def f_printa_tempo_trascorso(t_inizio, t_fine, nota=False):
    """Printa il tempo trascorso."""
    elapsed_tempo = timedelta(seconds=t_fine - t_inizio)
    
    giorni = f'{elapsed_tempo.days:01}'
    ore = f'{elapsed_tempo.seconds//3600:02}'
    minuti = f'{elapsed_tempo.seconds//60%60:02}'
    secondi = f'{elapsed_tempo.seconds%60:02}'
    millisecondi = elapsed_tempo.microseconds / 1000
    
    msg = f'{int(secondi)}.{int(millisecondi)} sec'
    
    if int(minuti) > 0:
        msg = f'{minuti}:{secondi} min'
    
    if int(ore) > 0:
        msg = f'{ore}:{minuti}:{secondi} ore'
    
    if int(giorni) > 0:
        if int(giorni) == 1:
            msg = f'{giorni} giorno, {ore}:{minuti}:{secondi} ore'
        else:
            msg = f'{giorni} giorni, {ore}:{minuti}:{secondi} ore'
    
    if nota:
        msg = f'{nota}: {msg}'
        
    print(msg)


plt.rc('font', family='DejaVu Sans', weight='normal', size=8)

lista_possibili_cartelle_lavoro = [
    '/media/daniele/Daniele2TB/repo/rigrigliare_modelli',
    '/run/media/daniele.carnevale/Daniele2TB/repo/rigrigliare_modelli',
]

cartella_lavoro = [x for x in lista_possibili_cartelle_lavoro if os.path.exists(x)][0]
os.chdir(cartella_lavoro)
del (lista_possibili_cartelle_lavoro)

lista_possibili_ARC_STORICO = [
    '/media/daniele/Daniele2TB/piccolo_ARC_STORICO',
    '/mnt/ARC_STORICO'
    ]

cartella_ARC_STORICO = [x for x in lista_possibili_ARC_STORICO if os.path.exists(x)][0]
del (lista_possibili_ARC_STORICO)

# %%

cartella_file = f'{cartella_ARC_STORICO}/ECMWF/2026/03/14'
nome_file = 'ecmf_0.1_2026031400_181x161_2_20_34_50_pf_13.grb'

# cartella_file = f'{cartella_ARC_STORICO}/BOLAM/2025/02/13'
# nome_file = 'bo08_2025021300.grib2'
# nome_file = 'molita15_2025021300.grib2'
# nome_file = 'molita15sfc_2025021300.grib2'

t_inizio = time.time()
lista_ds = cfgrib.open_datasets(f'{cartella_file}/{nome_file}', backend_kwargs={'indexpath': f'/tmp/{nome_file}_lista_ds.idx'})
f_printa_tempo_trascorso(t_inizio, time.time(), nota='Tempo per aprire il file grib')

df_attrs = f_dataframe_ds_variabili(lista_ds)

# %%
ds = lista_ds[df_attrs.loc['2t']['id_ds']]['2t']

inizio_run = pd.to_datetime(ds['time'].values)
tempi = pd.to_datetime(ds['valid_time'].values)
lat, lon = ds['latitude'].values, ds['longitude'].values

try:
    lon_2D, lat_2D = np.meshgrid(ds['longitude'], ds['latitude'])
except MemoryError:
    lon_2D, lat_2D = ds['longitude'].values, ds['latitude'].values

np_v = ds.values[0, ...]

plt.pcolormesh(ds['longitude'].values, ds['latitude'].values, np_v, shading='auto', cmap='viridis')
# plt.imshow(np_v, cmap='viridis')
plt.colorbar(label='Valori originali')
plt.title('originale')
plt.show()
plt.close()

# %%
"""
Il passo 0.01° in coordinate geografiche corrisponde approssimativamente a 1 km alle medie latitudini. Se hai bisogno di precisione maggiore, potresti dover calcolare le distanze con metodi geodetici.

Il metodo di interpolazione method='linear' è generalmente una buona scelta, ma puoi anche usare:
'nearest' per assegnare il valore del punto più vicino.
'cubic' per una maggiore precisione (più lento).

Se il dataset utilizza un sistema di coordinate proiettate (ad esempio UTM), dovrai convertire le coordinate in gradi o viceversa per mantenere la coerenza.

Se il dataset è molto grande, considera l'uso di dask per ottimizzare la gestione della memoria:

>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

import dask
ds = xr.open_dataset("tuo_file.nc", chunks={'latitude': 500, 'longitude': 500})
ds_interp = ds.interp(latitude=new_lat, longitude=new_lon)

<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

"""

t_inizio = time.time()

passo = 0.01

### Stessi estremi, diverso passo
# new_lat = np.arange(ds['latitude'].max(), ds['latitude'].min(), -passo)
# new_lon = np.arange(ds['longitude'].min(), ds['longitude'].max(), passo)

### Griglia random
new_lat = np.arange(50, 34, -passo)
new_lon = np.arange(2, 20, passo)

lon_2D_interp, lat_2D_interp = np.meshgrid(new_lon, new_lat)

np_v = ds.values[0, ...]

np_v_interp = griddata(
    (lon_2D.ravel(), lat_2D.ravel()),  # Coordinate originali
    np_v.ravel(),                      # Valori originali
    (lon_2D_interp, lat_2D_interp),    # Nuova griglia
    method='linear')                   # Metodi: 'linear', 'nearest', 'cubic'

f_printa_tempo_trascorso(t_inizio, time.time(), nota='Tempo per interpolare')

plt.pcolormesh(new_lon, new_lat, np_v_interp, shading='auto', cmap='viridis')
plt.colorbar(label='Valori interpolati')
plt.title(f'Interpolazione, passo {passo}')
plt.show()
plt.close()

print(f'{np_v.shape=}')
print(f'{np_v_interp.shape=}')

print('\n\nDone.')
