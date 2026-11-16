"""
mirbench — CLI de benchmarking de recuperação e identificação musical.

Subcomandos são adicionados incrementalmente, um por método/etapa:
  segment              Entrada 1: vídeo → trechos (sem rótulo).
  identify              Entrada 2: vídeo + trechos → trechos rotulados.
  precompute-separation Pré-computa stems de separação de fontes (BandIt Plus) para todos os itens.
  bench-segmentation    Benchmark de segmentação vs ground truth.
  bench-identification  Benchmark de identificação vs ground truth.
  bench-pipeline        Benchmark end-to-end: segmentador × identificador → frame accuracy.
  bench-all             Roda todos os métodos + atualiza as tabelas de docs/results.md.
  update-readme         Só regrava as tabelas de docs/results.md a partir de results/*.json.
  rescore               Repontua runs/ e results/ contra o GT atual, sem reclassificar.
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

    if args.source_separation == "cinematic":
        from mirbench.preprocessing.source_separation import separate_music_stem, stem_path
        precomputed = stem_path(video_path.parent, args.source_separation)
        if precomputed.exists():
            y = load_waveform(precomputed, sr=SR)
        else:
            y = separate_music_stem(y, SR)

    segmentation = SegmentationResult.load(args.segments)
    times = [(s.start_time, s.end_time) for s in segmentation.segments]

    identifier = IDENTIFIERS[args.method]
    predictions = identifier(y, SR, times, Path(args.references))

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
        cache_path=args.output,
        force=args.force,
        force_items=args.force_items,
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
        cache_path=args.output,
        force=args.force,
        force_items=args.force_items,
        source_separation=args.source_separation,
        runs_dir=args.runs_dir,
    )
    print(f"  segment_accuracy={result['mean_segment_accuracy']}  "
          f"({result['items_evaluated']} item(s))")
    if args.output:
        out_path = save_benchmark(result, args.output)
        print(f"\nResultado salvo em: {out_path}")


def _cmd_precompute_separation(args: argparse.Namespace) -> None:
    from mirbench.audio import SR, extract_audio, load_waveform, write_wav
    from mirbench.dataset import load_dataset
    from mirbench.preprocessing.source_separation import separate_music_stem, stem_path

    items = load_dataset(args.dataset, item_ids=args.items)
    ok, skipped, failed = 0, 0, []
    for item in items:
        out = stem_path(item.video_path.parent, args.sep)
        if out.exists() and not args.force:
            print(f"  {item.item_id}: já existe ({out.name}), pulando")
            skipped += 1
            continue
        try:
            wav_path = extract_audio(item.video_path)
            y = load_waveform(wav_path, sr=SR, duration=args.limit)
            print(f"  {item.item_id}: separando ({len(y)/SR:.1f}s de áudio)...")
            music = separate_music_stem(y, SR)
            out.parent.mkdir(parents=True, exist_ok=True)
            write_wav(music, SR, out)
            print(f"  {item.item_id}: salvo em {out}")
            ok += 1
        except Exception as exc:
            print(f"  {item.item_id}: FALHOU — {exc}")
            failed.append((item.item_id, exc))

    print(f"\n{ok} computado(s), {skipped} pulado(s)", end="")
    if failed:
        print(f", {len(failed)} falhou(aram):")
        for iid, exc in failed:
            print(f"  - {iid}: {exc}")
    else:
        print()


def _cmd_bench_pipeline(args: argparse.Namespace) -> None:
    from mirbench.benchmark import save_benchmark
    from mirbench.benchmark.pipeline import METRIC_KEYS, run_pipeline_benchmark

    result = run_pipeline_benchmark(
        dataset_root=args.dataset,
        seg_method=args.seg_method,
        id_method=args.id_method,
        limit=args.limit,
        item_ids=args.items,
        cache_path=args.output,
        force=args.force,
        force_items=args.force_items,
        source_separation=args.source_separation,
        metric=args.metric,
        min_confidence=args.min_confidence,
        runs_dir=args.runs_dir,
    )
    mean_key = f"mean_{METRIC_KEYS[args.metric]}"
    print(f"  {mean_key}={result[mean_key]}  "
          f"({result['items_evaluated']} item(s))")
    if args.metric == "majority":
        print(f"  mean_coverage={result['mean_coverage']}  min_confidence={result['min_confidence']}")
    if args.metric == "selective":
        print(f"  min_confidence={result['min_confidence']}  loss_rate={result['mean_loss_rate']}  "
              f"mean_confidence={result['mean_confidence']}  (agregado por tempo: "
              f"selective_accuracy={result['pooled_selective_accuracy']}  loss_rate={result['pooled_loss_rate']}  "
              f"mean_confidence={result['pooled_mean_confidence']})")
    if args.output:
        out_path = save_benchmark(result, args.output)
        print(f"\nResultado salvo em: {out_path}")


def _cmd_rescore(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from mirbench.benchmark.rescore import StaleDetailError, rescore_all
    from mirbench.dataset import load_dataset

    gt = {item.item_id: item.ground_truth().segments for item in load_dataset(args.dataset)}
    try:
        written = rescore_all(gt, args.runs_dir, args.results_dir, limit=args.limit,
                              source_separation=None if args.source_separation == "all" else args.source_separation)
    except StaleDetailError as exc:
        parser.error(f"{exc} (nada foi gravado)")
    for path in written:
        print(f"  {path}")
    print(f"{len(written)} arquivo(s) repontuado(s) contra o GT de {args.dataset} ({len(gt)} item(s))")


def _cmd_update_readme(args: argparse.Namespace) -> None:
    from mirbench.benchmark.report import update_readme_tables

    update_readme_tables(args.readme, results_dir=args.results_dir)
    print(f"Tabelas de {args.readme} atualizadas a partir de {args.results_dir}/")


def _cmd_bench_all(args: argparse.Namespace) -> None:
    from mirbench.benchmark import save_benchmark
    from mirbench.benchmark.identification import run_identification_benchmark
    from mirbench.benchmark.report import update_readme_tables
    from mirbench.benchmark.segmentation import run_segmentation_benchmark

    results_dir = Path(args.results_dir)
    failures: list[tuple[str, str, Exception]] = []

    for method in SEGMENTERS:
        out_path = results_dir / f"bench_segmentation_{method}.json"
        print(f"\n== bench-segmentation --method {method} ==")
        try:
            result = run_segmentation_benchmark(
                dataset_root=args.dataset, method=method,
                cache_path=out_path, force=args.force,
            )
            save_benchmark(result, out_path)
            print(f"  ok — {result['items_evaluated']} item(s) -> {out_path}")
        except Exception as exc:
            print(f"  [FALHOU] {exc}")
            failures.append(("segmentation", method, exc))

    for method in IDENTIFIERS:
        out_path = results_dir / f"bench_identification_{method}.json"
        print(f"\n== bench-identification --method {method} ==")
        try:
            result = run_identification_benchmark(
                dataset_root=args.dataset, method=method,
                cache_path=out_path, force=args.force,
            )
            save_benchmark(result, out_path)
            print(f"  ok — {result['items_evaluated']} item(s) -> {out_path}")
        except Exception as exc:
            print(f"  [FALHOU] {exc}")
            failures.append(("identification", method, exc))

    update_readme_tables(args.readme, results_dir=results_dir)
    print(f"\nTabelas de {args.readme} atualizadas a partir de {results_dir}/")

    if failures:
        print(f"\n{len(failures)} método(s) falharam:")
        for kind, method, exc in failures:
            print(f"  - {kind}/{method}: {exc}")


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
        "--source-separation", choices=["none", "cinematic"], default="none",
        dest="source_separation",
        help="Separação de fontes aplicada ao áudio de consulta antes da identificação "
             "(default: none; cinematic=BandIt Plus, requer extra ossl + MIRBENCH_MSS_DIR)",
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
    sp.add_argument(
        "--force", action="store_true",
        help="Ignora o cache em --output e recalcula todos os itens",
    )
    sp.add_argument(
        "--force-items", nargs="+",
        help="Recalcula só os item_ids listados, mesmo que já estejam no cache",
    )

    sp = subparsers.add_parser(
        "bench-identification",
        help="Benchmark de identificação: segment accuracy vs ground truth.",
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
    sp.add_argument(
        "--force", action="store_true",
        help="Ignora o cache em --output e recalcula todos os itens",
    )
    sp.add_argument(
        "--force-items", nargs="+",
        help="Recalcula só os item_ids listados, mesmo que já estejam no cache",
    )
    sp.add_argument(
        "--source-separation", choices=["none", "cinematic"], default="none",
        dest="source_separation",
        help="Separação de fontes aplicada ao áudio de consulta (default: none)",
    )
    sp.add_argument(
        "--runs-dir", default=None, dest="runs_dir",
        help="Salva JSON detalhado (gt vs pred por segmento) nesta pasta. "
             "Todos os itens são recomputados quando esta flag está ativa.",
    )

    sp = subparsers.add_parser(
        "precompute-separation",
        help="Pré-computa stems de separação de fontes e salva em items/{id}/stems/.",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument(
        "--sep", choices=["cinematic"], default="cinematic",
        help="Tipo de separação (default: cinematic = BandIt Plus)",
    )
    sp.add_argument("--items", nargs="+", help="Filtrar item_ids específicos (default: todos)")
    sp.add_argument(
        "--limit", type=float, default=1800.0,
        help="Limite de tempo em segundos por item (default: 1800.0)",
    )
    sp.add_argument(
        "--force", action="store_true",
        help="Recomputa mesmo que o stem já exista",
    )

    sp = subparsers.add_parser(
        "bench-pipeline",
        help="Benchmark end-to-end: segmentador × identificador → frame accuracy (ou majority vote).",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument(
        "--seg-method", required=True, choices=[*SEGMENTERS, "ground_truth"], dest="seg_method",
        help="Método de segmentação ('ground_truth' = fronteiras do GT, para o teto do pipeline)",
    )
    sp.add_argument(
        "--id-method", required=True, choices=list(IDENTIFIERS), dest="id_method",
        help="Método de identificação",
    )
    sp.add_argument("--items", nargs="+", help="Filtrar item_ids específicos (default: todos)")
    sp.add_argument(
        "--limit", type=float, default=1800.0,
        help="Limite de tempo em segundos por item (default: 1800.0)",
    )
    sp.add_argument("-o", "--output", help="Caminho do JSON de saída (opcional)")
    sp.add_argument(
        "--force", action="store_true",
        help="Ignora o cache em --output e recalcula todos os itens",
    )
    sp.add_argument(
        "--force-items", nargs="+",
        help="Recalcula só os item_ids listados, mesmo que já estejam no cache",
    )
    sp.add_argument(
        "--metric", choices=["frame", "majority", "selective"], default="frame",
        help="frame: frame_accuracy por grade de 1s (default). majority: "
             "por trecho previsto, acerta se bate com o rótulo do GT que mais "
             "tempo ocupa dentro do trecho (majority_vote_accuracy). selective: "
             "grade de 1s só sobre os trechos que passaram pelo filtro --min-confidence; "
             "reporta selective_accuracy, loss_rate e mean_confidence",
    )
    sp.add_argument(
        "--min-confidence", type=float, default=None, dest="min_confidence",
        help="(com --metric majority ou selective) trechos 'unknown' ou com confidence "
             "abaixo do limiar são abstenções (descartados inteiros, sem merge). "
             "Default: desligado (todo trecho conta). A escala varia por método.",
    )
    sp.add_argument(
        "--source-separation", choices=["none", "cinematic"], default="none",
        dest="source_separation",
        help="Separação de fontes antes da identificação (default: none)",
    )
    sp.add_argument(
        "--runs-dir", default=None, dest="runs_dir",
        help="Grava, nesta pasta, <seg>_<id>[_majority].json com a predição de cada "
             "trecho previsto (gt majoritário, pureza, correto). Não altera -o. Itens "
             "sem detalhe já gravado são recalculados mesmo que estejam no cache de -o.",
    )

    sp = subparsers.add_parser(
        "rescore",
        help="Repontua runs/ e results/ contra o GT atual usando as predições já gravadas (sem reclassificar). "
             "Itens fora do dataset são descartados; falha sem gravar nada se algum item estiver obsoleto "
             "(fronteiras do GT ou limite de áudio mudaram).",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument("--runs-dir", default="runs", dest="runs_dir", help="Pasta com o detalhe por trecho (default: runs)")
    sp.add_argument("--results-dir", default="results", dest="results_dir", help="Pasta com os bench_*.json (default: results)")
    sp.add_argument("--limit", type=float, default=1800.0, help="Limite de tempo em segundos por item (default: 1800.0)")
    sp.add_argument(
        "--source-separation", choices=["none", "cinematic", "all"], default="none", dest="source_separation",
        help="Só repontua os detalhes feitos com esta separação de fontes (default: none; os demais ficam intocados)",
    )

    sp = subparsers.add_parser(
        "update-readme",
        help="Regrava as tabelas de resultados de docs/results.md a partir de results/*.json.",
    )
    sp.add_argument("--readme", default="docs/results.md",
                    help="Documento com os marcadores de resultados (default: docs/results.md)")
    sp.add_argument(
        "--results-dir", default="results",
        help="Pasta com os bench_*.json (default: results)",
    )

    sp = subparsers.add_parser(
        "bench-all",
        help="Roda bench-segmentation e bench-identification pra todos os métodos "
             "registrados, com cache incremental, e atualiza as tabelas de docs/results.md.",
    )
    sp.add_argument("--dataset", required=True, help="Raiz do dataset (items/)")
    sp.add_argument(
        "--results-dir", default="results",
        help="Pasta onde salvar/ler bench_*.json (default: results)",
    )
    sp.add_argument("--readme", default="docs/results.md",
                    help="Documento com os marcadores de resultados (default: docs/results.md)")
    sp.add_argument(
        "--force", action="store_true",
        help="Ignora o cache e recalcula todos os itens de todos os métodos",
    )

    args = parser.parse_args()

    if args.command == "bench-pipeline" and args.min_confidence is not None and args.metric == "frame":
        parser.error("--min-confidence só se aplica a --metric majority ou selective")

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
    elif args.command == "precompute-separation":
        _cmd_precompute_separation(args)
    elif args.command == "bench-pipeline":
        _cmd_bench_pipeline(args)
    elif args.command == "update-readme":
        _cmd_update_readme(args)
    elif args.command == "rescore":
        _cmd_rescore(args, parser)
    elif args.command == "bench-all":
        _cmd_bench_all(args)


if __name__ == "__main__":
    main()
