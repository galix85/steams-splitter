"""Línea de órdenes: `separar cancion.wav -o salida/`."""

import argparse
import os
import sys
import time
from pathlib import Path

# Debe fijarse antes de importar torch
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import __version__, audio, bateria, demezcla, dispositivo, pesos  # noqa: E402


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="separar", description="Separa canciones (WAV, MP3 o FLAC) en sus partes."
    )
    parser.add_argument("canciones", nargs="+", type=Path, help="ficheros de entrada")
    parser.add_argument("-o", "--salida", type=Path, default=Path("salida"),
                        help="carpeta de salida (por defecto: salida/)")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--modelo", choices=demezcla.MODELOS, default=demezcla.MODELO_POR_DEFECTO,
                       help="htdemucs_6s: 6 stems (por defecto). htdemucs_ft: 4 stems")
    grupo.add_argument("--comparar", action="store_true",
                       help="ejecuta los dos modelos, cada uno en su subcarpeta")
    parser.add_argument("--bateria", action="store_true",
                        help="separa además la batería en bombo, caja, toms, hi-hat, ride y crash")
    parser.add_argument("--dispositivo", choices=dispositivo.OPCIONES, default="auto")
    parser.add_argument("--pasadas", type=int, default=1, choices=range(0, 11), metavar="N",
                        help="pasadas desplazadas de Demucs: más es algo mejor y más lento")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _procesar(cancion, destino, modelo, separador_bateria, equipo, args) -> None:
    onda = audio.cargar(cancion)
    inicio = time.perf_counter()
    stems = demezcla.separar(modelo, onda, equipo, args.pasadas)
    for nombre, stem in stems.items():
        audio.guardar(stem, destino / f"{nombre}.wav")
    segundos = onda.shape[1] / audio.FRECUENCIA
    print(f"  {destino}: {segundos:.1f} s de audio en {time.perf_counter() - inicio:.1f} s "
          f"({equipo})")

    if separador_bateria is None:
        return
    inicio = time.perf_counter()
    for nombre, pieza in bateria.separar(separador_bateria, stems["bateria"]).items():
        audio.guardar(pieza, destino / "bateria" / f"{nombre}.wav")
    print(f"  {destino / 'bateria'}: batería separada en {time.perf_counter() - inicio:.1f} s")


def main(argv: list[str] | None = None) -> int:
    args = crear_parser().parse_args(argv)

    nombres = [c.stem for c in args.canciones]
    repetidos = sorted({n for n in nombres if nombres.count(n) > 1})
    if repetidos:
        print(f"Error: varias entradas comparten carpeta de salida: {', '.join(repetidos)}",
              file=sys.stderr)
        return 2

    try:
        equipo = dispositivo.elegir(args.dispositivo)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    elegidos = demezcla.MODELOS if args.comparar else (args.modelo,)
    fallos = 0
    try:
        separador_bateria = bateria.cargar_modelo(equipo) if args.bateria else None
        for nombre_modelo in elegidos:
            modelo = demezcla.cargar_modelo(nombre_modelo)
            for cancion in args.canciones:
                destino = args.salida / cancion.stem
                if args.comparar:
                    destino = destino / nombre_modelo
                try:
                    _procesar(cancion, destino, modelo, separador_bateria, equipo, args)
                except audio.ErrorDeAudio as error:
                    print(f"Error: {error}", file=sys.stderr)
                    fallos += 1
    except (OSError, pesos.ErrorDeIntegridad) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
