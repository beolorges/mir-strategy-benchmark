"""
mirbench — CLI de benchmarking de recuperação e identificação musical.

Subcomandos são adicionados incrementalmente, um por método/etapa:
  import-vmdb          Importa o dataset do TCC para o layout de mirbench.
  segment              Entrada 1: vídeo → trechos (sem rótulo).
  identify              Entrada 2: vídeo + trechos → trechos rotulados.
  bench-segmentation    Benchmark de segmentação vs ground truth.
  bench-identification  Benchmark de identificação vs ground truth.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mirbench",
        description="Musical Retrieval Identification Benchmarking CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("version", help="Mostra a versão instalada.")

    args = parser.parse_args()

    if args.command == "version":
        from mirbench import __version__
        print(__version__)


if __name__ == "__main__":
    main()
