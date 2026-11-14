"""Testes da métrica frame-level e do run_pipeline_benchmark."""

import json

import pytest

import mirbench.benchmark.identification as ident_bench
import mirbench.benchmark.pipeline as pipeline_mod
import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.pipeline import (
    NO_MUSIC,
    frame_accuracy,
    frame_labels,
    majority_gt_label,
    majority_vote_accuracy,
    majority_vote_stats,
    run_pipeline_benchmark,
    segment_detail,
)
from mirbench.schemas import (
    IdentificationResult,
    LabeledSegment,
    Segment,
    SegmentationResult,
)


# ── frame_labels ──────────────────────────────────────────────────────────────

def test_frame_labels_perfect_coverage():
    """Um único segmento cobrindo toda a duração — todos os frames recebem o rótulo."""
    segs = [(0.0, 10.0, "a")]
    labels = frame_labels(segs, resolution=1.0, limit=10.0)
    assert len(labels) == 10
    assert all(lb == "a" for lb in labels)


def test_frame_labels_gap_becomes_no_music():
    """Gap entre segmentos → frames no gap recebem NO_MUSIC."""
    segs = [(0.0, 3.0, "a"), (7.0, 10.0, "b")]
    labels = frame_labels(segs, resolution=1.0, limit=10.0)
    assert labels[0] == "a"   # centro 0.5s → coberto por "a"
    assert labels[2] == "a"   # centro 2.5s → coberto por "a"
    assert labels[3] == NO_MUSIC  # centro 3.5s → gap
    assert labels[6] == NO_MUSIC  # centro 6.5s → gap
    assert labels[7] == "b"   # centro 7.5s → coberto por "b"


def test_frame_labels_empty_segments():
    """Sem segmentos → todos os frames são NO_MUSIC."""
    labels = frame_labels([], resolution=1.0, limit=5.0)
    assert len(labels) == 5
    assert all(lb == NO_MUSIC for lb in labels)


def test_frame_labels_zero_limit():
    """Limite zero → lista vazia."""
    assert frame_labels([(0.0, 10.0, "a")], resolution=1.0, limit=0.0) == []


def test_frame_labels_half_second_resolution():
    """Resolução de 0.5s: 10s → 20 frames."""
    segs = [(0.0, 10.0, "x")]
    labels = frame_labels(segs, resolution=0.5, limit=10.0)
    assert len(labels) == 20
    assert all(lb == "x" for lb in labels)


def test_frame_labels_boundary_edge():
    """Centro do frame exatamente na borda do segmento não deve cair dentro."""
    # seg cobre [0, 1), centro do frame 1 = 1.5s → fora do seg → NO_MUSIC
    segs = [(0.0, 1.0, "a")]
    labels = frame_labels(segs, resolution=1.0, limit=3.0)
    assert labels[0] == "a"
    assert labels[1] == NO_MUSIC
    assert labels[2] == NO_MUSIC


# ── frame_accuracy ────────────────────────────────────────────────────────────

def test_frame_accuracy_perfect():
    assert frame_accuracy(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_frame_accuracy_all_wrong():
    assert frame_accuracy(["a", "b"], ["x", "y"]) == 0.0


def test_frame_accuracy_partial():
    acc = frame_accuracy(["a", "b", "c", "d"], ["a", "b", "x", "x"])
    assert acc == pytest.approx(0.5, abs=1e-4)


def test_frame_accuracy_empty():
    assert frame_accuracy([], []) == 0.0


# ── majority_gt_label / majority_vote_accuracy ─────────────────────────────────

def test_majority_gt_label_single_segment_covers_window():
    gt = [(0.0, 20.0, "a")]
    assert majority_gt_label(gt, 0.0, 10.0) == "a"


def test_majority_gt_label_picks_larger_overlap():
    gt = [(0.0, 3.0, "a"), (3.0, 10.0, "b")]  # a=3s, b=7s
    assert majority_gt_label(gt, 0.0, 10.0) == "b"


def test_majority_gt_label_sums_multiple_fragments_of_same_label():
    # "a" aparece duas vezes dentro da janela, soma 6s; "b" aparece 1x, 4s.
    gt = [(0.0, 3.0, "a"), (3.0, 7.0, "b"), (7.0, 10.0, "a")]
    assert majority_gt_label(gt, 0.0, 10.0) == "a"


def test_majority_gt_label_no_overlap_is_silence():
    gt = [(20.0, 30.0, "a")]
    assert majority_gt_label(gt, 0.0, 10.0) == NO_MUSIC


def test_majority_gt_label_ignores_time_outside_the_window():
    gt = [(0.0, 1.0, "a"), (1.0, 10.0, "b"), (10.0, 50.0, "c")]
    assert majority_gt_label(gt, 0.0, 10.0) == "b"


def test_majority_gt_label_prefers_time_over_center_point():
    """O centro da janela (5s) cai em 'c' (3s-6s, só 3s de duração), mas a
    maioria de tempo real é 'b' (6s-10s, 4s) -- prova que não é point-sampling
    no centro (como `frame_labels` faz), e sim soma de sobreposição."""
    gt = [(0.0, 3.0, "a"), (3.0, 6.0, "c"), (6.0, 10.0, "b")]
    assert majority_gt_label(gt, 0.0, 10.0) == "b"


def test_majority_vote_accuracy_all_correct():
    gt = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
    pred = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
    assert majority_vote_accuracy(gt, pred) == 1.0


def test_majority_vote_accuracy_counts_by_segment_not_time():
    """2 trechos previstos, durações iguais: o primeiro acerta, o segundo erra
    -> 0.5, independente de quanto tempo cada trecho ocupa."""
    gt = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
    pred = [(0.0, 10.0, "a"), (10.0, 20.0, "x")]
    assert majority_vote_accuracy(gt, pred) == 0.5


def test_majority_vote_accuracy_empty_pred_is_zero():
    assert majority_vote_accuracy([(0.0, 10.0, "a")], []) == 0.0


def test_frame_labels_accepts_four_tuples_with_confidence():
    segs = [(0.0, 5.0, "a", 0.9), (5.0, 10.0, "b", 0.4)]
    labels = frame_labels(segs, resolution=1.0, limit=10.0)
    assert labels == ["a"] * 5 + ["b"] * 5


MIN_CONF_GT = [(0.0, 40.0, "a")]
MIN_CONF_PRED = [
    (0.0, 10.0, "a", 0.9),         # correto
    (10.0, 20.0, "b", 0.9),        # errado
    (20.0, 30.0, "unknown", 0.9),  # abstenção (unknown)
    (30.0, 40.0, "a", 0.0),        # abstenção se min_confidence > 0
]


def test_majority_vote_default_counts_every_segment_unknown_is_wrong():
    # sem min_confidence não há abstenção: 2 certos de 4, cobertura total
    acc, cov = majority_vote_stats(MIN_CONF_GT, MIN_CONF_PRED)
    assert acc == pytest.approx(0.5)
    assert cov == 1.0
    assert majority_vote_accuracy(MIN_CONF_GT, MIN_CONF_PRED) == pytest.approx(0.5)


def test_majority_vote_min_confidence_makes_low_confidence_and_unknown_abstain():
    acc, cov = majority_vote_stats(MIN_CONF_GT, MIN_CONF_PRED, min_confidence=0.01)
    # respondidos: os dois primeiros -> 1 certo de 2; cobertura 2 de 4
    assert acc == pytest.approx(0.5)
    assert cov == pytest.approx(0.5)


def test_majority_vote_abstention_is_visible_in_coverage():
    gt = [(0.0, 20.0, "a")]
    pred = [(0.0, 10.0, "a", 0.9), (10.0, 20.0, "a", 0.001)]
    acc, cov = majority_vote_stats(gt, pred, min_confidence=0.01)
    assert acc == 1.0 and cov == pytest.approx(0.5)  # acerto perfeito, mas só metade respondida


def test_majority_vote_none_confidence_never_abstains():
    gt = [(0.0, 20.0, "a")]
    pred = [(0.0, 10.0, "a", None), (10.0, 20.0, "b", None)]
    assert majority_vote_stats(gt, pred, min_confidence=0.5) == (0.5, 1.0)


def test_majority_vote_all_abstain_is_zero_not_error():
    gt = [(0.0, 10.0, "a")]
    pred = [(0.0, 10.0, "unknown", 0.0)]
    assert majority_vote_stats(gt, pred, min_confidence=0.01) == (0.0, 0.0)


def test_majority_vote_stats_empty_pred():
    assert majority_vote_stats([(0.0, 10.0, "a")], []) == (0.0, 0.0)


# ── run_pipeline_benchmark ────────────────────────────────────────────────────

def _fake_segment_item(item, method, limit=None):
    gt = item.ground_truth()
    return SegmentationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[Segment(start_time=s.start_time, end_time=s.end_time) for s in gt.segments],
    )


def _fake_identify_item(item, method, limit=None, source_separation="none", segmentation=None):
    """Rotula cada trecho recebido com o `file` do trecho de GT que cobre seu centro.

    Sem `segmentation`, opera sobre as fronteiras do ground truth (como o
    `bench-identification`). Com `segmentation`, opera sobre a saída do
    segmentador — é assim que o `bench-pipeline` mede o pipeline real.
    """
    gt = item.ground_truth()
    src = segmentation.segments if segmentation is not None else gt.segments

    def _label(seg):
        mid = (seg.start_time + seg.end_time) / 2
        for g in gt.segments:
            if g.start_time <= mid < g.end_time:
                return g.file
        return "unknown"

    return IdentificationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[
            LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=_label(s))
            for s in src
        ],
    )


def test_run_pipeline_benchmark_perfect_pipeline(dataset_root, monkeypatch):
    """Segmentação + identificação perfeitas → frame_accuracy = 1.0."""
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    result = run_pipeline_benchmark(
        dataset_root, seg_method="self_similarity", id_method="chroma",
    )
    assert result["seg_method"] == "self_similarity"
    assert result["id_method"] == "chroma"
    assert result["items_evaluated"] == 2
    assert result["mean_frame_accuracy"] == 1.0


def test_run_pipeline_benchmark_aggregates_two_items(dataset_root, monkeypatch):
    """mean_frame_accuracy é a média dos dois items."""
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    result = run_pipeline_benchmark(
        dataset_root, seg_method="self_similarity", id_method="chroma",
    )
    assert set(result["items"]) == {"item-a", "item-b"}
    for v in result["items"].values():
        assert "frame_accuracy" in v
        assert "effective_limit_sec" in v


def test_run_pipeline_benchmark_empty_dataset_raises(tmp_path):
    (tmp_path / "items").mkdir()
    with pytest.raises(ValueError):
        run_pipeline_benchmark(tmp_path, seg_method="energy", id_method="chroma")


def test_run_pipeline_benchmark_source_separation_propagated(dataset_root, monkeypatch):
    """source_separation é passado para identify_item."""
    sep_values = []

    def _spy_identify(item, method, limit=None, source_separation="none", segmentation=None):
        sep_values.append(source_separation)
        return _fake_identify_item(item, method, limit=limit, segmentation=segmentation)

    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify)

    run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma",
        source_separation="cinematic",
    )
    assert all(v == "cinematic" for v in sep_values)
    assert len(sep_values) == 2


def test_run_pipeline_benchmark_cache_reuse(dataset_root, tmp_path, monkeypatch):
    """Items já no cache não chamam segment_item nem identify_item."""
    cache = tmp_path / "pipe.json"
    cache.write_text(json.dumps({
        "seg_method": "energy",
        "id_method": "chroma",
        "items": {
            "item-a": {"frame_accuracy": 0.75, "effective_limit_sec": 10.0,
                       "gt_segments": 1, "pred_segments": 1},
            "item-b": {"frame_accuracy": 0.80, "effective_limit_sec": 10.0,
                       "gt_segments": 1, "pred_segments": 1},
        },
    }))

    seg_calls: list[str] = []
    id_calls:  list[str] = []

    def _seg_spy(item, method, limit=None):
        seg_calls.append(item.item_id)
        return _fake_segment_item(item, method, limit=limit)

    def _id_spy(item, method, limit=None, source_separation="none", segmentation=None):
        id_calls.append(item.item_id)
        return _fake_identify_item(item, method, limit=limit, segmentation=segmentation)

    monkeypatch.setattr(seg_bench, "segment_item", _seg_spy)
    monkeypatch.setattr(ident_bench, "identify_item", _id_spy)

    result = run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma", cache_path=cache,
    )
    assert seg_calls == []
    assert id_calls  == []
    assert result["items"]["item-a"]["frame_accuracy"] == 0.75


def test_run_pipeline_benchmark_force_recomputes(dataset_root, tmp_path, monkeypatch):
    """force=True ignora o cache."""
    calls = []

    def _seg_spy(item, method, limit=None):
        calls.append(item.item_id)
        return _fake_segment_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _seg_spy)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    cache = tmp_path / "pipe.json"
    run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma", cache_path=cache,
    )
    calls.clear()
    run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma",
        cache_path=cache, force=True,
    )
    assert sorted(calls) == ["item-a", "item-b"]


def test_run_pipeline_benchmark_scores_over_segmenter_boundaries(dataset_root, monkeypatch):
    """O identificador roda sobre as fronteiras do segmentador, não do GT.

    GT do fixture: um trecho (0, 10, track_0001.wav). O segmentador falso
    devolve dois trechos (0, 5) e (5, 10); o identificador falso acerta o
    primeiro e erra o segundo. frame_accuracy deve ser 0.5 — só possível se
    as fronteiras do segmentador chegaram à pontuação.
    """
    def _seg(item, method, limit=None):
        return SegmentationResult(
            item_id=item.item_id, video_file="video.mp4", method=method,
            segments=[Segment(start_time=0.0, end_time=5.0),
                      Segment(start_time=5.0, end_time=10.0)],
        )

    def _id(item, method, limit=None, source_separation="none", segmentation=None):
        segs = segmentation.segments  # AttributeError se o bug (segmentation=None) voltar
        files = ["track_0001.wav", "track_0002.wav"]
        return IdentificationResult(
            item_id=item.item_id, video_file="video.mp4", method=method,
            segments=[LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=f)
                      for s, f in zip(segs, files)],
        )

    monkeypatch.setattr(seg_bench, "segment_item", _seg)
    monkeypatch.setattr(ident_bench, "identify_item", _id)

    result = run_pipeline_benchmark(dataset_root, seg_method="energy", id_method="chroma")
    assert result["items"]["item-a"]["frame_accuracy"] == pytest.approx(0.5)
    assert result["items"]["item-a"]["pred_segments"] == 2


def test_run_pipeline_benchmark_ground_truth_seg_method(dataset_root, monkeypatch):
    """seg_method='ground_truth' usa as fronteiras do GT e nunca chama segment_item."""
    seg_calls: list[str] = []

    def _seg_spy(item, method, limit=None):
        seg_calls.append(item.item_id)
        return _fake_segment_item(item, method, limit=limit)

    def _id(item, method, limit=None, source_separation="none", segmentation=None):
        assert segmentation is not None
        assert segmentation.method == "ground_truth"
        return _fake_identify_item(item, method, segmentation=segmentation)

    monkeypatch.setattr(seg_bench, "segment_item", _seg_spy)
    monkeypatch.setattr(ident_bench, "identify_item", _id)

    result = run_pipeline_benchmark(
        dataset_root, seg_method="ground_truth", id_method="chroma",
    )
    assert seg_calls == []
    assert result["seg_method"] == "ground_truth"
    assert result["mean_frame_accuracy"] == 1.0


def test_run_pipeline_benchmark_majority_metric(dataset_root, monkeypatch):
    """metric='majority' pontua por trecho previsto (não por frame de tempo)."""
    def _seg(item, method, limit=None):
        return SegmentationResult(
            item_id=item.item_id, video_file="video.mp4", method=method,
            segments=[Segment(start_time=0.0, end_time=4.0),
                      Segment(start_time=4.0, end_time=10.0)],
        )

    def _id(item, method, limit=None, source_separation="none", segmentation=None):
        segs = segmentation.segments
        files = ["track_0001.wav", "track_0002.wav"]
        return IdentificationResult(
            item_id=item.item_id, video_file="video.mp4", method=method,
            segments=[LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=f)
                      for s, f in zip(segs, files)],
        )

    monkeypatch.setattr(seg_bench, "segment_item", _seg)
    monkeypatch.setattr(ident_bench, "identify_item", _id)

    result = run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma", metric="majority",
    )
    # GT do fixture: (0, 10, track_0001.wav) inteiro. Trecho [0,4) -> maioria
    # de GT = track_0001.wav -> bate com o previsto -> correto. Trecho [4,10)
    # -> maioria de GT também é track_0001.wav -> previsto é track_0002.wav
    # -> errado. 1 de 2 -> 0.5.
    assert result["metric"] == "majority"
    assert result["items"]["item-a"]["majority_vote_accuracy"] == pytest.approx(0.5)
    assert result["mean_majority_vote_accuracy"] == pytest.approx(0.5)


def test_run_pipeline_benchmark_cache_is_metric_aware(dataset_root, tmp_path, monkeypatch):
    """Um cache escrito com metric='frame' não é reaproveitado por metric='majority'."""
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    cache = tmp_path / "pipe.json"

    run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma",
        cache_path=cache, metric="frame",
    )
    result = run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma",
        cache_path=cache, metric="majority",
    )
    assert "majority_vote_accuracy" in result["items"]["item-a"]


def test_run_pipeline_benchmark_majority_reports_coverage_and_threshold(dataset_root, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    result = run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma", metric="majority",
    )
    entry = result["items"]["item-a"]
    assert entry["coverage"] == 1.0 and entry["min_confidence"] is None
    assert result["mean_coverage"] == 1.0 and result["min_confidence"] is None


def test_run_pipeline_benchmark_min_confidence_requires_majority(dataset_root):
    with pytest.raises(ValueError):
        run_pipeline_benchmark(
            dataset_root, seg_method="energy", id_method="chroma",
            metric="frame", min_confidence=0.01,
        )


def test_run_pipeline_benchmark_cache_is_threshold_aware(dataset_root, tmp_path, monkeypatch):
    """Item medido com outro min_confidence não é reaproveitado do cache."""
    calls = []

    def _id(item, method, limit=None, source_separation="none", segmentation=None):
        calls.append(item.item_id)
        return _fake_identify_item(item, method, limit, source_separation, segmentation)

    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _id)
    cache = tmp_path / "pipe.json"
    kwargs = dict(seg_method="energy", id_method="chroma", cache_path=cache, metric="majority")

    from mirbench.benchmark import save_benchmark

    save_benchmark(run_pipeline_benchmark(dataset_root, **kwargs), cache)
    n = len(calls)
    run_pipeline_benchmark(dataset_root, **kwargs)  # mesmo limiar: cache
    assert len(calls) == n
    run_pipeline_benchmark(dataset_root, min_confidence=0.01, **kwargs)  # limiar novo: recalcula
    assert len(calls) > n


def test_run_pipeline_benchmark_legacy_majority_cache_is_reused_as_default(dataset_root, tmp_path, monkeypatch):
    """Registros antigos (sem coverage/min_confidence) valem para o modo padrão."""
    calls = []

    def _id(*a, **k):
        calls.append(1)
        return _fake_identify_item(*a, **k)

    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _id)
    cache = tmp_path / "pipe.json"
    cache.write_text(json.dumps({"items": {"item-a": {
        "majority_vote_accuracy": 0.5, "effective_limit_sec": 10.0,
        "gt_segments": 1, "pred_segments": 2,
    }}}))
    result = run_pipeline_benchmark(
        dataset_root, seg_method="energy", id_method="chroma",
        cache_path=cache, metric="majority", item_ids=["item-a"],
    )
    assert calls == []
    assert result["mean_majority_vote_accuracy"] == 0.5
    assert result["mean_coverage"] is None  # registro antigo não tem cobertura


def test_run_pipeline_benchmark_invalid_metric_raises(dataset_root):
    with pytest.raises(ValueError):
        run_pipeline_benchmark(
            dataset_root, seg_method="energy", id_method="chroma", metric="bogus",
        )


def test_cli_bench_pipeline_accepts_ground_truth_seg_method(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    out = tmp_path / "pipe.json"
    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "ground_truth", "--id-method", "chroma", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["seg_method"] == "ground_truth"
    assert payload["mean_frame_accuracy"] == 1.0


# ── CLI bench-pipeline ────────────────────────────────────────────────────────

import sys
from mirbench.cli.main import main


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def test_cli_bench_pipeline_writes_json(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    out = tmp_path / "pipe.json"
    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "energy", "--id-method", "chroma", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["mean_frame_accuracy"] == 1.0
    assert payload["items_evaluated"] == 2


def test_cli_bench_pipeline_without_output(dataset_root, monkeypatch, capsys):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "energy", "--id-method", "chroma",
    ])
    out = capsys.readouterr().out
    assert "frame_accuracy=1.0" in out


def test_cli_bench_pipeline_min_confidence_flag(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    out = tmp_path / "pipe.json"
    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "energy", "--id-method", "chroma",
        "--metric", "majority", "--min-confidence", "0.01", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["min_confidence"] == 0.01
    assert "mean_coverage" in payload


def test_cli_bench_pipeline_min_confidence_rejected_with_frame_metric(dataset_root, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    with pytest.raises(SystemExit):
        _run(monkeypatch, [
            "bench-pipeline", "--dataset", str(dataset_root),
            "--seg-method", "energy", "--id-method", "chroma",
            "--metric", "frame", "--min-confidence", "0.01",
        ])


def test_cli_bench_pipeline_majority_metric(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    out = tmp_path / "pipe.json"
    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "energy", "--id-method", "chroma",
        "--metric", "majority", "-o", str(out),
    ])
    payload = json.loads(out.read_text())
    assert payload["metric"] == "majority"
    assert payload["mean_majority_vote_accuracy"] == 1.0


# ── detalhe por trecho (--runs-dir) ───────────────────────────────────────────

def test_segment_detail_segment_crossing_two_tracks():
    """Trecho 0-10 cobre a (0-3) e b (3-10): maioria b, pureza 0.7, 2 rótulos de GT."""
    gt = [(0.0, 3.0, "a"), (3.0, 10.0, "b")]
    d = segment_detail(gt, 0.0, 10.0, "a", 0.5)
    assert d == {
        "start_time": 0.0, "end_time": 10.0, "pred": "a", "confidence": 0.5,
        "gt": "b", "correct": False, "gt_purity": 0.7, "gt_labels": 2,
    }


def test_segment_detail_pure_segment_is_correct():
    d = segment_detail([(0.0, 10.0, "a")], 2.0, 6.0, "a", None)
    assert d["gt"] == "a" and d["correct"] is True
    assert d["gt_purity"] == 1.0 and d["gt_labels"] == 1
    assert d["confidence"] is None


def test_segment_detail_purity_counts_time_outside_gt_as_impure():
    """Só metade do trecho tem GT: pureza é sobre a duração do trecho inteiro."""
    d = segment_detail([(0.0, 5.0, "a")], 0.0, 10.0, "a", 0.9)
    assert d["gt"] == "a" and d["gt_purity"] == 0.5 and d["gt_labels"] == 1


def test_segment_detail_no_gt_overlap():
    d = segment_detail([(20.0, 30.0, "a")], 0.0, 10.0, "unknown", 0.1)
    assert d["gt"] == NO_MUSIC and d["gt_purity"] == 0.0 and d["gt_labels"] == 0
    assert d["correct"] is False


def test_segment_detail_zero_duration_segment_has_zero_purity():
    d = segment_detail([(0.0, 10.0, "a")], 5.0, 5.0, "a", 0.5)
    assert d["gt_purity"] == 0.0 and d["gt_labels"] == 0


def test_segment_detail_does_not_round_times():
    d = segment_detail([(0.0, 10.0, "a")], 0.12345678, 7.87654321, "a", 0.5)
    assert d["start_time"] == 0.12345678 and d["end_time"] == 7.87654321


def _two_track_gt(dataset_root, item_id="item-a"):
    path = dataset_root / "items" / item_id / "ground_truth.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["segments"] = [
        {"start_time": 0.0, "end_time": 4.0, "duration": 4.0, "file": "track_0001.wav"},
        {"start_time": 4.0, "end_time": 10.0, "duration": 6.0, "file": "track_0002.wav"},
    ]
    path.write_text(json.dumps(data), encoding="utf-8")


def _fixed_boundaries_segment_item(bounds):
    def _seg(item, method, limit=None):
        gt = item.ground_truth()
        return SegmentationResult(
            item_id=gt.item_id, video_file=gt.video_file, method=method,
            segments=[Segment(start_time=a, end_time=b) for a, b in bounds],
        )
    return _seg


def _label_by_index(labels, confidences=None):
    def _ident(item, method, limit=None, source_separation="none", segmentation=None):
        gt = item.ground_truth()
        segs = segmentation.segments
        return IdentificationResult(
            item_id=gt.item_id, video_file=gt.video_file, method=method,
            segments=[
                LabeledSegment(
                    start_time=s.start_time, end_time=s.end_time, file=labels[i],
                    confidence=None if confidences is None else confidences[i],
                )
                for i, s in enumerate(segs)
            ],
        )
    return _ident


def _counting_identify(calls):
    def _spy(item, method, limit=None, source_separation="none", segmentation=None):
        calls.append(item.item_id)
        return _fake_identify_item(item, method, limit=limit, segmentation=segmentation)
    return _spy


def _read_detail(runs, name):
    return json.loads((runs / name).read_text(encoding="utf-8"))


def test_runs_dir_writes_every_predicted_segment_with_gt_info(dataset_root, tmp_path, monkeypatch):
    _two_track_gt(dataset_root)
    # trecho 0-6 cruza as duas faixas (4s de 0001, 2s de 0002); 6-8 é puro; 8-10 vira unknown
    monkeypatch.setattr(seg_bench, "segment_item",
                        _fixed_boundaries_segment_item([(0.0, 6.0), (6.0, 8.0), (8.0, 10.0)]))
    monkeypatch.setattr(ident_bench, "identify_item", _label_by_index(
        ["track_0001.wav", "track_0001.wav", "unknown"], [0.9, 0.4, 0.1]))
    runs = tmp_path / "runs"

    run_pipeline_benchmark(dataset_root, "grid", "nmfp", item_ids=["item-a"], runs_dir=runs)

    payload = _read_detail(runs, "grid_nmfp.json")
    assert payload["seg_method"] == "grid" and payload["id_method"] == "nmfp"
    entry = payload["items"]["item-a"]
    assert entry["effective_limit_sec"] == 10.0
    s0, s1, s2 = entry["segments"]
    assert s0 == {
        "start_time": 0.0, "end_time": 6.0, "pred": "track_0001.wav", "confidence": 0.9,
        "gt": "track_0001.wav", "correct": True, "gt_purity": round(4 / 6, 4), "gt_labels": 2,
    }
    assert s1["gt"] == "track_0002.wav" and s1["correct"] is False
    assert s1["gt_purity"] == 1.0 and s1["gt_labels"] == 1
    # abstenção/unknown também é gravada
    assert s2["pred"] == "unknown" and s2["correct"] is False and s2["confidence"] == 0.1


def test_runs_dir_filename_has_majority_suffix(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "energy", "chroma", metric="majority", runs_dir=runs)
    assert (runs / "energy_chroma_majority.json").exists()
    assert not (runs / "energy_chroma.json").exists()


def test_runs_dir_does_not_change_results_numbers(dataset_root, tmp_path, monkeypatch):
    _two_track_gt(dataset_root)
    monkeypatch.setattr(seg_bench, "segment_item",
                        _fixed_boundaries_segment_item([(0.0, 6.0), (6.0, 10.0)]))
    monkeypatch.setattr(ident_bench, "identify_item", _label_by_index(
        ["track_0001.wav", "track_0002.wav"], [0.9, 0.8]))
    for metric in ("frame", "majority"):
        base = run_pipeline_benchmark(dataset_root, "grid", "nmfp", metric=metric)
        with_runs = run_pipeline_benchmark(
            dataset_root, "grid", "nmfp", metric=metric, runs_dir=tmp_path / "runs")
        assert with_runs == base
        for entry in with_runs["items"].values():
            assert "segments" not in entry


def test_runs_dir_recomputes_cached_item_without_detail(dataset_root, tmp_path, monkeypatch):
    cache = tmp_path / "pipe.json"
    cache.write_text(json.dumps({"items": {
        "item-a": {"frame_accuracy": 0.75, "effective_limit_sec": 10.0, "gt_segments": 1, "pred_segments": 1},
        "item-b": {"frame_accuracy": 0.80, "effective_limit_sec": 10.0, "gt_segments": 1, "pred_segments": 1},
    }}))
    id_calls: list[str] = []
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _counting_identify(id_calls))
    runs = tmp_path / "runs"

    result = run_pipeline_benchmark(
        dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs)
    assert sorted(id_calls) == ["item-a", "item-b"]
    assert result["items"]["item-a"]["frame_accuracy"] == 1.0
    assert set(_read_detail(runs, "energy_chroma.json")["items"]) == {"item-a", "item-b"}


def test_runs_dir_reuses_cache_only_for_items_with_detail(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    cache = tmp_path / "pipe.json"
    # 1ª rodada: só item-a, com detalhe.
    first = run_pipeline_benchmark(
        dataset_root, "energy", "chroma", item_ids=["item-a"], runs_dir=runs)
    # results/ passa a ter item-b sem detalhe (ex.: rodada antiga sem --runs-dir)
    first["items"]["item-b"] = {"frame_accuracy": 0.5, "effective_limit_sec": 10.0,
                                "gt_segments": 1, "pred_segments": 1}
    cache.write_text(json.dumps(first))

    id_calls: list[str] = []
    monkeypatch.setattr(ident_bench, "identify_item", _counting_identify(id_calls))
    run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs)
    assert id_calls == ["item-b"]   # item-a tem detalhe e cache; item-b não tem detalhe
    assert set(_read_detail(runs, "energy_chroma.json")["items"]) == {"item-a", "item-b"}


def test_runs_dir_detail_without_results_cache_is_not_enough(dataset_root, tmp_path, monkeypatch):
    """Item com detalhe mas sem entrada no cache de results/ também é recalculado."""
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "energy", "chroma", runs_dir=runs)
    id_calls: list[str] = []
    monkeypatch.setattr(ident_bench, "identify_item", _counting_identify(id_calls))
    run_pipeline_benchmark(dataset_root, "energy", "chroma", runs_dir=runs)  # sem cache_path
    assert sorted(id_calls) == ["item-a", "item-b"]


def test_runs_dir_keeps_existing_detail_of_items_not_in_this_run(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "energy", "chroma", item_ids=["item-a"], runs_dir=runs)
    run_pipeline_benchmark(dataset_root, "energy", "chroma", item_ids=["item-b"], runs_dir=runs)
    assert set(_read_detail(runs, "energy_chroma.json")["items"]) == {"item-a", "item-b"}


def test_runs_dir_ignores_detail_from_other_source_separation(dataset_root, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "energy_chroma.json").write_text(json.dumps({
        "source_separation": "cinematic",
        "items": {"item-a": {"effective_limit_sec": 10.0, "segments": []}},
    }))
    cache = tmp_path / "pipe.json"
    cache.write_text(json.dumps({"items": {"item-a": {
        "frame_accuracy": 0.7, "effective_limit_sec": 10.0, "gt_segments": 1, "pred_segments": 1}}}))
    id_calls: list[str] = []
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _counting_identify(id_calls))
    run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache,
                           item_ids=["item-a"], runs_dir=runs)
    assert id_calls == ["item-a"]
    detail = _read_detail(runs, "energy_chroma.json")
    assert detail["source_separation"] == "none"
    assert detail["items"]["item-a"]["segments"]


def test_runs_dir_force_and_force_items_recompute(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    cache = tmp_path / "pipe.json"
    first = run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs)
    cache.write_text(json.dumps(first))
    id_calls: list[str] = []
    monkeypatch.setattr(ident_bench, "identify_item", _counting_identify(id_calls))

    run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs)
    assert id_calls == []   # tudo com detalhe e cache: nada recalculado
    run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs,
                           force_items=["item-b"])
    assert id_calls == ["item-b"]
    id_calls.clear()
    run_pipeline_benchmark(dataset_root, "energy", "chroma", cache_path=cache, runs_dir=runs, force=True)
    assert sorted(id_calls) == ["item-a", "item-b"]


def test_runs_dir_does_not_alter_segment_times_or_labels(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item",
                        _fixed_boundaries_segment_item([(0.123456789, 3.987654321), (3.987654321, 10.0)]))
    monkeypatch.setattr(ident_bench, "identify_item", _label_by_index(
        ["track_0001.wav", "track_0002.wav"], [0.123456789, None]))
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "grid", "nmfp", item_ids=["item-a"], runs_dir=runs)
    segs = _read_detail(runs, "grid_nmfp.json")["items"]["item-a"]["segments"]
    assert [(s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in segs] == [
        (0.123456789, 3.987654321, "track_0001.wav", 0.123456789),
        (3.987654321, 10.0, "track_0002.wav", None),
    ]


def test_cli_bench_pipeline_runs_dir(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)
    runs = tmp_path / "runs"
    out = tmp_path / "pipe.json"
    _run(monkeypatch, [
        "bench-pipeline", "--dataset", str(dataset_root),
        "--seg-method", "energy", "--id-method", "chroma",
        "-o", str(out), "--runs-dir", str(runs),
    ])
    assert "segments" not in json.loads(out.read_text())["items"]["item-a"]
    detail = _read_detail(runs, "energy_chroma.json")
    assert detail["items"]["item-a"]["segments"][0]["gt"] == "track_0001.wav"
