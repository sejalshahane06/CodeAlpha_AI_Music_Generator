"""Unit tests covering constants, verified metrics, strict model errors, MIDI analysis, and UI imports."""

from __future__ import annotations

import importlib.util
import io
import unittest

import torch

from models.base import (
    CheckpointMissingError,
    ModelArchitectureMissingError,
    expected_head_sizes,
)
from models.registry import get_all_model_statuses, get_model_status, load_pretrained_model
from services.analysis import (
    build_accuracy_comparison_chart,
    build_loss_comparison_chart,
    build_validation_loss_chart,
    load_comparison_results,
)
from services.audio_renderer import get_audio_backend_status
from services.config import (
    DATASET_INFO,
    DURATION_BINS,
    DURATION_STEP,
    MAX_PITCH,
    MIN_PITCH,
    MODEL_ORDER,
    PITCH_CLASSES,
    SEQUENCE_LENGTH,
    TIME_BINS,
    TIME_STEP,
    VELOCITY_BINS,
)
from services.generation import sample_next_token
from services.midi_processor import (
    MIDIValidationError,
    decode_events_to_midi_bytes,
    encode_midi_to_events,
    load_default_seed_bytes,
    load_midi_from_bytes,
    midi_pitch_to_name,
    prepare_seed_window,
    validate_event_constants,
)

HAS_PRETTY_MIDI = importlib.util.find_spec("pretty_midi") is not None


class TestEncodingAndConfig(unittest.TestCase):
    def test_exact_colab_encoding_constants(self) -> None:
        self.assertEqual(MIN_PITCH, 21)
        self.assertEqual(MAX_PITCH, 108)
        self.assertEqual(PITCH_CLASSES, 88)
        self.assertEqual(DURATION_BINS, 100)
        self.assertEqual(VELOCITY_BINS, 16)
        self.assertEqual(TIME_BINS, 201)
        self.assertAlmostEqual(DURATION_STEP, 0.05)
        self.assertAlmostEqual(TIME_STEP, 0.01)
        self.assertEqual(SEQUENCE_LENGTH, 64)
        self.assertTrue(validate_event_constants())
        self.assertEqual(
            expected_head_sizes(),
            {"pitch": 88, "duration": 100, "velocity": 16, "time": 201},
        )

    def test_dataset_metadata(self) -> None:
        self.assertEqual(DATASET_INFO["name"], "MAESTRO v3")
        self.assertEqual(DATASET_INFO["total_records"], 1276)
        self.assertEqual(DATASET_INFO["train_records"], 962)
        self.assertEqual(DATASET_INFO["validation_records"], 137)
        self.assertEqual(DATASET_INFO["test_records"], 177)

    def test_pitch_name_conversion(self) -> None:
        self.assertEqual(midi_pitch_to_name(21), "A0")
        self.assertEqual(midi_pitch_to_name(60), "C4")
        self.assertEqual(midi_pitch_to_name(69), "A4")
        self.assertEqual(midi_pitch_to_name(108), "C8")


class TestVerifiedComparisonMetrics(unittest.TestCase):
    def test_exact_held_out_values(self) -> None:
        df = load_comparison_results().set_index("model")
        self.assertEqual(list(df.index), ["LSTM", "Transformer", "Hybrid", "Weighted Hybrid"])

        # Validation loss (Weighted Hybrid must be flagged non-comparable)
        self.assertAlmostEqual(df.loc["LSTM", "validation_loss"], 2.3577, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "validation_loss"], 2.1431, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "validation_loss"], 2.1330, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "validation_loss"], 2.4086, places=4)
        self.assertTrue(bool(df.loc["LSTM", "validation_loss_comparable"]))
        self.assertTrue(bool(df.loc["Transformer", "validation_loss_comparable"]))
        self.assertTrue(bool(df.loc["Hybrid", "validation_loss_comparable"]))
        self.assertFalse(bool(df.loc["Weighted Hybrid", "validation_loss_comparable"]))

        # Test loss
        self.assertAlmostEqual(df.loc["LSTM", "test_loss"], 2.2794, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "test_loss"], 2.0431, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "test_loss"], 2.0379, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "test_loss"], 2.0439, places=4)

        # Attribute accuracies
        self.assertAlmostEqual(df.loc["LSTM", "pitch_accuracy_pct"], 11.9967, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "pitch_accuracy_pct"], 30.8282, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "pitch_accuracy_pct"], 31.0732, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "pitch_accuracy_pct"], 32.5965, places=4)

        self.assertAlmostEqual(df.loc["LSTM", "duration_accuracy_pct"], 48.9137, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "duration_accuracy_pct"], 50.7135, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "duration_accuracy_pct"], 50.7541, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "duration_accuracy_pct"], 49.4846, places=4)

        self.assertAlmostEqual(df.loc["LSTM", "velocity_accuracy_pct"], 30.4861, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "velocity_accuracy_pct"], 32.8775, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "velocity_accuracy_pct"], 32.6185, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "velocity_accuracy_pct"], 33.4836, places=4)

        self.assertAlmostEqual(df.loc["LSTM", "time_accuracy_pct"], 26.6927, places=4)
        self.assertAlmostEqual(df.loc["Transformer", "time_accuracy_pct"], 29.0605, places=4)
        self.assertAlmostEqual(df.loc["Hybrid", "time_accuracy_pct"], 29.0384, places=4)
        self.assertAlmostEqual(df.loc["Weighted Hybrid", "time_accuracy_pct"], 29.6764, places=4)

    def test_comparison_charts_build_cleanly(self) -> None:
        df = load_comparison_results()
        self.assertEqual(len(build_loss_comparison_chart(df).data), 1)
        self.assertEqual(len(build_validation_loss_chart(df).data), 2)
        self.assertEqual(len(build_accuracy_comparison_chart(df).data), 4)


class TestStrictModelRegistry(unittest.TestCase):
    def test_all_four_models_registered(self) -> None:
        statuses = get_all_model_statuses()
        self.assertEqual([s.key for s in statuses], MODEL_ORDER)

    def test_all_four_models_ready_and_load_strictly(self) -> None:
        for key in MODEL_ORDER:
            status = get_model_status(key)
            self.assertTrue(status.architecture_available, f"{key} architecture should be available")
            if status.checkpoint_exists:
                bundle = load_pretrained_model(key, use_streamlit_cache=False)
                self.assertEqual(bundle.spec.key, key)
                self.assertIsNotNone(bundle.model)
                self.assertFalse(bundle.model.training)


class TestSamplingAndAudio(unittest.TestCase):
    def test_greedy_and_topk_sampling(self) -> None:
        logits = torch.tensor([0.1, 0.2, 10.0, 0.0, -5.0])
        self.assertEqual(sample_next_token(logits, temperature=0.0), 2)
        gen = torch.Generator().manual_seed(123)
        chosen = sample_next_token(logits, temperature=0.5, top_k=2, generator=gen)
        self.assertIn(chosen, {1, 2})

    def test_audio_backend_status_never_crashes(self) -> None:
        res = get_audio_backend_status()
        self.assertIsInstance(res.available, bool)
        self.assertTrue(len(res.message) > 10)

    def test_seed_window_length(self) -> None:
        short_events = [(39, 10, 8, 25), (43, 8, 9, 25)]
        win = prepare_seed_window(short_events, SEQUENCE_LENGTH)
        self.assertEqual(len(win), SEQUENCE_LENGTH)
        self.assertEqual(win[-1], short_events[-1])


class TestMIDIValidationAndAnalysis(unittest.TestCase):
    def test_empty_and_invalid_midi_rejected(self) -> None:
        with self.assertRaises(MIDIValidationError):
            load_midi_from_bytes(b"", filename="empty.mid")
        with self.assertRaises(MIDIValidationError):
            load_midi_from_bytes(b"not a midi file", filename="bad.mid")

    @unittest.skipUnless(HAS_PRETTY_MIDI, "pretty_midi is not installed in this environment")
    def test_roundtrip_encode_decode_and_analyze(self) -> None:
        from services.analysis import (
            analyze_midi_bytes,
            build_duration_distribution_chart,
            build_ioi_distribution_chart,
            build_piano_roll_chart,
            build_pitch_class_chart,
            build_pitch_distribution_chart,
            build_velocity_distribution_chart,
        )

        # C major arpeggio fixture (generated solely in unit test, never used as fake model output)
        sample_events = [
            (60 - MIN_PITCH, 10, 10, 0),
            (64 - MIN_PITCH, 10, 11, 50),
            (67 - MIN_PITCH, 10, 9, 50),
            (72 - MIN_PITCH, 20, 12, 50),
            (67 - MIN_PITCH, 10, 8, 75),
            (64 - MIN_PITCH, 10, 9, 50),
        ]
        midi_bytes = decode_events_to_midi_bytes(sample_events)
        midi_obj = load_midi_from_bytes(midi_bytes, filename="fixture.mid")
        encoded = encode_midi_to_events(midi_obj)
        self.assertEqual(len(encoded), len(sample_events))

        result = analyze_midi_bytes(midi_bytes, label="fixture.mid")
        self.assertEqual(result.total_notes, 6)
        self.assertEqual(result.unique_pitches, 4)
        self.assertEqual(result.pitch_min_name, "C4")
        self.assertEqual(result.pitch_max_name, "C5")
        self.assertGreater(result.duration_seconds, 0.0)
        self.assertGreater(result.pitch_entropy_bits, 0.0)

        # Ensure all Plotly charts build without errors
        for chart_fn in (
            build_piano_roll_chart,
            build_pitch_distribution_chart,
            build_pitch_class_chart,
            build_duration_distribution_chart,
            build_velocity_distribution_chart,
            build_ioi_distribution_chart,
        ):
            fig = chart_fn(result)
            self.assertIsNotNone(fig.to_dict())

        # Empty MIDI (valid header, zero notes) should raise MIDIValidationError
        import pretty_midi

        empty_pm = pretty_midi.PrettyMIDI()
        buf = io.BytesIO()
        empty_pm.write(buf)
        with self.assertRaises(MIDIValidationError):
            analyze_midi_bytes(buf.getvalue(), label="empty_notes.mid")

    @unittest.skipUnless(HAS_PRETTY_MIDI, "pretty_midi is not installed in this environment")
    def test_bundled_default_seed_valid_and_encodes_to_64_events(self) -> None:
        loaded = load_default_seed_bytes()
        self.assertIsNotNone(loaded, "assets/default_seed.mid must exist and be non-empty")
        raw, name = loaded
        self.assertEqual(name, "default_seed.mid")
        self.assertTrue(raw.startswith(b"MThd"))

        midi_obj = load_midi_from_bytes(raw, filename=name)
        events = encode_midi_to_events(midi_obj)
        self.assertEqual(len(events), SEQUENCE_LENGTH)
        for p, d, v, t in events:
            self.assertTrue(0 <= p < PITCH_CLASSES)
            self.assertTrue(1 <= d <= DURATION_BINS)  # 1-indexed matching Colab duration_embedding (101 rows)
            self.assertTrue(0 <= v < VELOCITY_BINS)
            self.assertTrue(0 <= t < TIME_BINS)

        window = prepare_seed_window(events, SEQUENCE_LENGTH)
        self.assertEqual(len(window), SEQUENCE_LENGTH)


if __name__ == "__main__":
    unittest.main()
