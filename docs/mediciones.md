# Mediciones

Equipo: Apple M1, 16 GB, macOS. Python 3.11, PyTorch 2.16. CUDA, Linux y Windows no
se han probado.

## Tiempo de proceso (30 s de audio)

| Paso | GPU (MPS) | CPU |
|---|---|---|
| Fase 1, `htdemucs_6s` | 6–9 s | 10–11 s |
| Fase 1, `htdemucs_ft` | 21 s | 42 s |
| Fase 2, batería | 22 s | 100 s |

No incluye la descarga de pesos ni la carga del modelo. GPU y CPU dan el mismo
resultado en la fase 1 (diferencia de pico del orden de 1e-6).

## Fase 1: calidad y sangrado con música real

50 fragmentos de 7 s de MUSDB18 (340 s), mediana por pista. Más es mejor en ambas
columnas. SDR: parecido con el original. SIR: poco sangrado de otras pistas.

| Pista | SDR 6s | SIR 6s | SDR ft | SIR ft |
|---|---|---|---|---|
| batería | 9,4 | 21,3 | 9,9 | 22,7 |
| bajo | 8,2 | 20,9 | 9,3 | 21,5 |
| otros | 4,8 | 13,0 | 5,3 | 13,0 |
| voz | 8,6 | 18,3 | 8,5 | 18,8 |

- `htdemucs_ft` es algo mejor en batería, bajo y otros, igual en voz, y unas 3–4
  veces más lento.
- MUSDB18 no tiene pistas de guitarra ni de piano: en `htdemucs_6s` se suman a
  "otros" para comparar. **La calidad del piano y de la guitarra no está medida.**
- El SIR es una aproximación propia (ver `scripts/medir.py`), no comparable con las
  cifras publicadas con museval.

## Fase 2: batería

Solo hay medición con la batería **sintética** de `scripts/audio_sintetico.py`,
porque no disponemos de grabaciones reales con las piezas por separado.

| Pieza | SDR fase 2 sola | SIR fase 2 sola | SDR fases 1+2 | SIR fases 1+2 |
|---|---|---|---|---|
| bombo | 38,7 | 48,9 | 14,6 | 48,6 |
| caja | 2,0 | 17,2 | 2,8 | 19,3 |
| toms | -1,8 | -1,0 | -0,6 | 0,4 |
| hi-hat | 1,2 | 1,0 | 1,1 | 0,7 |
| ride | -0,2 | -15,6 | -0,1 | -16,1 |
| crash | -4,1 | -36,0 | -4,2 | -37,2 |

- El bombo se separa bien; la caja, con poco sangrado, pero pierde parte de su
  sonido, que acaba en los toms.
- El ride sintético acaba casi todo en `crash`, y hay mezcla entre crash y hi-hat.
  Los platos sintéticos son ruido filtrado, así que **esto no permite saber cómo
  se comporta con platos reales**. Falta medirlo o, al menos, escucharlo.

## Batería: DrumSep frente a la opción B

Mismo audio sintético. Para comparar, `ride` y `crash` de DrumSep se suman en
"platos", porque la opción B no los distingue.

| Pieza (fase 2 sola) | SDR DrumSep | SIR DrumSep | SDR opción B | SIR opción B |
|---|---|---|---|---|
| bombo | 38,7 | 48,9 | 6,4 | 33,1 |
| caja | 2,0 | 17,3 | 4,0 | 9,2 |
| toms | -1,8 | -1,0 | -5,0 | -1,6 |
| hi-hat | 1,2 | 5,2 | 10,6 | 33,4 |
| platos | 6,0 | 20,3 | 1,6 | 19,5 |

| Pieza (fases 1+2) | SDR DrumSep | SIR DrumSep | SDR opción B | SIR opción B |
|---|---|---|---|---|
| bombo | 14,6 | 48,6 | 5,8 | 36,3 |
| caja | 2,8 | 19,3 | 2,9 | 7,2 |
| toms | -0,6 | 0,4 | -4,6 | -1,7 |
| hi-hat | 1,1 | 4,9 | 7,3 | 29,3 |
| platos | 5,9 | 26,4 | 1,6 | 19,5 |

- Sumados como "platos", DrumSep separa bien los platos: el problema de la tabla
  anterior es sobre todo que confunde ride con crash.
- Las bandas de la opción B se eligieron a mano y este audio sintético es sencillo,
  así que es probable que con grabaciones reales salga peor.
- Tiempo de 30 s: DrumSep ~21 s (MPS), opción B ~1 s (CPU).

## Cómo repetirlo

```bash
uv run python scripts/medir.py
uv run --with imageio-ffmpeg python scripts/medir.py --musdb carpeta/MUSDB18-7/test
```

Las muestras de MUSDB18 se descargan de <https://zenodo.org/records/3270814>. Son
para uso de investigación y no se incluyen en este repositorio.
