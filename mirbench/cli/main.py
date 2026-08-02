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


def _cmd_import_vmdb(args: argparse.Namespace) -> None:
    from mirbench.importers.vmdb import import_vmdb

    imported = import_vmdb(
        source=args.source,
        dest=args.dest,
        mode=args.mode,
        slugs=args.slugs,
    )
    print(f"{len(imported)} item(s) importado(s) para {args.dest}:")
    for item_id in imported:
        print(f"  - {item_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mirbench",
        description="Musical Retrieval Identification Benchmarking CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("version", help="Mostra a versão instalada.")

    sp = subparsers.add_parser(
        "import-vmdb",
        help="Importa tcc/vmdb/dataset para o layout de mirbench.",
    )
    sp.add_argument("--source", required=True, help="Raiz de tcc/vmdb/dataset")
    sp.add_argument("--dest", required=True, help="Raiz do dataset de destino")
    sp.add_argument(
        "--mode", choices=["link", "copy"], default="link",
        help="link (symlink/hardlink, default) ou copy (duplica os arquivos)",
    )
    sp.add_argument("--slugs", nargs="+", help="Filtrar slugs específicos (default: todos)")

    args = parser.parse_args()

    if args.command == "version":
        from mirbench import __version__
        print(__version__)
    elif args.command == "import-vmdb":
        _cmd_import_vmdb(args)


if __name__ == "__main__":
    main()
