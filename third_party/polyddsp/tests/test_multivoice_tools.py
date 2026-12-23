"""Split handling, and a smoke test on the artificial dataset: a few training
steps, evaluation and rendering. CPU, small network."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import multivoice_make_example  # noqa: E402
import multivoice_render  # noqa: E402
from polyddsp import data_v7, train_multivoice  # noqa: E402


def fake_take(folder, name, sidecar='{"split": "train"}'):
    (folder / f"{name}.aiff").write_bytes(b"")
    (folder / f"{name}.json").write_text(sidecar)


def splits(folder, **kw):
    (folder / "splits.json").write_text(json.dumps(kw))


def stems(takes):
    return [a.stem for a, _, _ in takes]


class TestSplits:
    def test_test_sidecars_are_never_opened(self, tmp_path, monkeypatch):
        for i in (1, 4, 7):
            fake_take(tmp_path, f"snd_curve_{i:03d}", "{}" if i != 7 else "not json")
        splits(tmp_path, train=["curve_001"], val=["curve_004"], test=["curve_007"])
        opened = []
        read_text = Path.read_text
        monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (
            opened.append(self.name), read_text(self, *a, **k))[1])
        assert stems(data_v7.list_takes(tmp_path, "train")) == ["snd_curve_001"]
        assert stems(data_v7.list_takes(tmp_path, "val")) == ["snd_curve_004"]
        assert "snd_curve_007.json" not in opened

    @pytest.mark.parametrize("entry", ["curve_001", "001", 1, "snd_curve_001"])
    def test_entry_forms(self, tmp_path, entry):
        fake_take(tmp_path, "snd_curve_001")
        fake_take(tmp_path, "snd_curve_002", "not json")          # not listed
        splits(tmp_path, train=[entry], val=[])
        assert stems(data_v7.list_takes(tmp_path)) == ["snd_curve_001"]

    def test_whole_file_names(self, tmp_path):
        fake_take(tmp_path, "rain")
        splits(tmp_path, train=["rain"], val=[])
        assert stems(data_v7.list_takes(tmp_path)) == ["rain"]

    def test_without_splits_json_nothing_is_read(self, tmp_path):
        fake_take(tmp_path, "rain", "not json")
        with pytest.raises(FileNotFoundError, match="splits.json"):
            data_v7.list_takes(tmp_path)

    def test_contradictions_refused(self, tmp_path):
        fake_take(tmp_path, "snd_curve_001", '{"split": "test"}')
        splits(tmp_path, train=["curve_001"], val=[])
        with pytest.raises(ValueError, match="sidecar says"):
            data_v7.list_takes(tmp_path)
        splits(tmp_path, train=["curve_001"], val=[], test=[1])
        with pytest.raises(ValueError, match="both train and test"):
            data_v7.list_takes(tmp_path)


    def test_file_name_entry_matches_only_that_take(self, tmp_path):
        fake_take(tmp_path, "a_curve_001")
        fake_take(tmp_path, "b_curve_001", "not json")
        splits(tmp_path, train=["a_curve_001"], val=[])
        assert stems(data_v7.list_takes(tmp_path)) == ["a_curve_001"]

    @pytest.mark.parametrize("train,test", [(["a_curve_001"], ["curve_001"]),
                                            (["curve_001"], ["a_curve_001"])])
    def test_file_name_and_number_overlap(self, tmp_path, train, test):
        splits(tmp_path, train=train, val=[], test=test)
        with pytest.raises(ValueError, match="both train and test"):
            data_v7.list_takes(tmp_path)

    @pytest.mark.parametrize("split", ["train", "val"])
    @pytest.mark.parametrize("entry", ["curve_002", "b_curve_001"])
    def test_entry_without_file(self, tmp_path, split, entry):
        fake_take(tmp_path, "a_curve_001", "not json")        # nothing is opened
        lists = {"train": [], "val": [], "test": ["curve_007"]}
        lists[split] = [entry]
        splits(tmp_path, **lists)
        with pytest.raises(FileNotFoundError, match=f"{split} entries .*{entry}"):
            data_v7.list_takes(tmp_path)

    @pytest.mark.parametrize("lists,message", [
        ({"train": []}, "missing keys .*val"),
        ({"val": []}, "missing keys .*train"),
        ({"train": [], "val": [], "tset": []}, "unknown keys .*tset")])
    def test_keys(self, tmp_path, lists, message):
        splits(tmp_path, **lists)
        with pytest.raises(ValueError, match=message):
            data_v7.list_takes(tmp_path)


def test_example_train_evaluate_render(tmp_path):
    data = tmp_path / "data"
    multivoice_make_example.main([str(data), "--seconds", "6"])
    for path in data.glob("*.aiff"):                  # loader accepts every take
        if not path.stem.endswith("007"):
            take = data_v7.load_take(path)
            assert np.abs(take["continuous"]).max() > 1e-3
            assert np.abs(take["touch"]).max() > 1e-3
    for path in data.glob("*007.*"):                  # the test take stays closed
        path.chmod(0)

    cfg = yaml.safe_load((ROOT / "configs/multivoice/forestPad.yaml").read_text())
    cfg["model"].update(gru_hidden=8, mlp_hidden=8, mlp_layers=1)
    cfg["data_root"] = "nonexistent"                  # --data-root must win
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    train_multivoice.main(["--config", str(config), "--data-root", str(data),
                           "--out-dir", str(run), "--device", "cpu", "--steps", "3",
                           "--batch-size", "1", "--val-every", "3", "--ckpt-every", "3"])
    for name in ("best.pt", "last.pt", "ckpt_000003.pt", "val_log.csv", "oracle.json"):
        assert (run / name).is_file(), name

    out = tmp_path / "listen"
    metrics = multivoice_render.render(run / "best.pt", config, out,
                                       data_root=data, device="cpu")
    header, row = (run / "val_log.csv").read_text().split()
    logged = dict(zip(header.split(","), row.split(",")))
    for key in ("val_loss", "val_mix", "val_continuous", "val_touch"):
        assert math.isclose(metrics[key], float(logged[key]), rel_tol=1e-5), key

    wavs = sorted(p.name for p in out.glob("*.wav"))
    assert wavs == sorted(f"02_forestPad_curve_004_{s}_{k}.wav"
                          for s in ("mix", "continuous", "touch")
                          for k in ("recording", "model"))
    target = data_v7.load_take(data / "02_forestPad_curve_004.aiff", skip_s=0.0)
    for stem in ("mix", "continuous", "touch"):
        audio = sf.read(str(out / f"02_forestPad_curve_004_{stem}_recording.wav"),
                        dtype="float32")[0]
        assert np.array_equal(audio, target[stem][:len(audio)])     # unnormalized
