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
from pathlib import Path

from mirbench.identification import IDENTIFIERS
from mirbench.segmentation import SEGMENTERS


def _cmd_segment(args: argparse.Namespace) -> None:
    from mirbench.audio import extract_audio, load_waveform, SR
    from mirbench.schemas import Segment, SegmentationResult

    video_path = Path(args.video)
    wav_path = extract_audio(video_path)
    y = load_waveform(wav_path, sr=SR, duration=args.limit)

    segmenter = SEGMENTERS[args.method]
    raw_segments = segmenter(y, SR)

    item_id = args.item_id if args.item_id else video_path.parent.name
    result = SegmentationResult(
        item_id=item_id,
        video_file=video_path.name,
        method=args.method,
        segments=[Segment(start_time=s, end_time=e) for s, e in raw_segments],
    )
    out_path = result.save(args.output)
    print(f"{len(result.segments)} segmento(s) -> {out_path}")


def _cmd_identify(args: argparse.Namespace) -> None:
    from mirbench.audio import extract_audio, load_waveform, SR
    from mirbench.schemas import SegmentationResult, label_segments

    video_path = Path(args.video)
    wav_path = extract_audio(video_path)
    y = load_waveform(wav_path, sr=SR)

    segmentation = SegmentationResult.load(args.segments)
    times = [(s.start_time, s.end_time) for s in segmentation.segments]

    kwargs = {}
    if args.method == "chroma":
        if args.prefilter is not None:
            kwargs["prefilter"] = args.prefilter
        if args.top_k is not None:
            kwargs["top_k"] = args.top_k

    identifier = IDENTIFIERS[args.method]
    predictions = identifier(y, SR, times, Path(args.references), **kwargs)

    result = label_segments(segmentation, predictions, method=args.method)
    out_path = result.save(args.output)
    print(f"{len(result.segments)} segmento(s) rotulado(s) -> {out_path}")


def _cmd_bench_segmentation(args: argparse.Namespace) -> None:
    from mirbench.benchmark import save_benchmark
    from mirbench.benchmark.segmentation import run_segmentation_benchmark

    result = run_segmentation_benchmark(
        dataset_root=args.dataset,
        method=args.method,
        windows=tuple(args.windows),
        item_ids=args.items,
        limit=args.limit,
    )
    for window, scores in result["mean"].items():
        print(f"  janela={window}  precision={scores['precision']:.3f}  "
              f"recall={scores['recall']:.3f}  f1={scores['f1']:.3f}")
    if args.output:
        out_path = save_benchmark(result, args.output)
        print(f"\nResultado salvo em: {out_path}")


def _cmd_bench_identification(args: argparse.Namespace) -> None:
    from mirbench.benchmark import save_benchmark
    from mirbench.benchmark.identification import run_identification_benchmark

    result = run_identification_benchmark(
        dataset_root=args.dataset,
        method=args.method,
        limit=args.limit,
        item_ids=args.items,
    )
    print(f"  music_accuracy={result['mean_music_accuracy']}  "
          f"segment_accuracy={result['mean_segment_accuracy']}  "
          f"({result['items_evaluated']} item(s))")
    if args.output:
        out_path = save_benchmark(result, args.output)
        print(f"\nResultado salvo em: {out_path}")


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
        "segment",
        help="Entrada 1: vídeo -> trechos de música (sem rótulo).",
    )
    sp.add_argument("--video", required=True, help="Caminho do vídeo (ou áudio)")
    sp.add_argument("--item-id", help="Default: nome da pasta que contém o vídeo")
    sp.add_argument(
        "--method", required=True, choices=list(SEGMENTERS),
        help="Método de segmentação",
    )
    sp.add_argument(
        "--limit", type=float, default=None,
        help="Limite de tempo do vídeo em segundos (default: sem limite)",
    )
    sp.add_argument("-o", "--output", required=True, help="Caminho do JSON de saída")

    sp = subparsers.add_parser(
        "identify",
        help="Entrada 2: vídeo + trechos -> trechos rotulados (só acrescenta `file`).",
    )
    sp.add_argument("--video", required=True, help="Caminho do vídeo (ou áudio)")
    sp.add_argument("--segments", required=True, help="JSON produzido por `mirbench segment`")
    sp.add_argument("--references", required=True, help="Pasta com o catálogo de referências")
    sp.add_argument(
        "--method", required=True, choices=list(IDENTIFIERS),
        help="Método de identificação",
    )
    sp.add_argument(
        "--prefilter", choices=["onset", "none"], default=None,
        help="Só para --method chroma: pré-filtro de onset (default do método: onset)",
    )
    sp.add_argument(
        "--top-k", type=int, default=None,
        help="Só para --method chroma: tamanho do top-K do pré-filtro (default do método: 5)",
    )
    sp.add_argument("-o", "--output", required=True, help="Caminho do JSON de saída")

    sp = subparsers.add_parser(
        "bench-segmentation",
        help="Benchmark de segmentação: boundary F1 vs ground truth.",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument(
        "--method", required=True, choices=list(SEGMENTERS),
        help="Método de segmentação",
    )
    sp.add_argument("--items", nargs="+", help="Filtrar item_ids específicos (default: todos)")
    sp.add_argument(
        "--windows", nargs="+", type=float, default=[0.5, 3.0],
        help="Janelas de tolerância em segundos (default: 0.5 3.0)",
    )
    sp.add_argument(
        "--limit", type=float, default=1800.0,
        help="Limite de tempo em segundos por item (default: 1800.0)",
    )
    sp.add_argument("-o", "--output", help="Caminho do JSON de saída (opcional)")

    sp = subparsers.add_parser(
        "bench-identification",
        help="Benchmark de identificação: music/segment accuracy vs ground truth.",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument(
        "--method", required=True, choices=list(IDENTIFIERS),
        help="Método de identificação",
    )
    sp.add_argument("--items", nargs="+", help="Filtrar item_ids específicos (default: todos)")
    sp.add_argument(
        "--limit", type=float, default=1800.0,
        help="Limite de tempo em segundos por item (default: 1800.0)",
    )
    sp.add_argument("-o", "--output", help="Caminho do JSON de saída (opcional)")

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
    elif args.command == "segment":
        _cmd_segment(args)
    elif args.command == "identify":
        _cmd_identify(args)
    elif args.command == "bench-segmentation":
        _cmd_bench_segmentation(args)
    elif args.command == "bench-identification":
        _cmd_bench_identification(args)
    elif args.command == "import-vmdb":
        _cmd_import_vmdb(args)


if __name__ == "__main__":
    main()
