import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

SCRIPT = Path(__file__).parents[2] / "scripts/contact_d/export.py"
spec = importlib.util.spec_from_file_location("contact_export", SCRIPT)
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """(eager model, path of the .ts) made by the CLI from a synthetic checkpoint."""
    folder = tmp_path_factory.mktemp("export")
    torch.manual_seed(0)
    model = ex.ContactModel(3)
    with torch.no_grad():
        model.decoder[-1].weight.mul_(4)
    torch.save(dict(schema="contact_d_ckpt_v1", variant="3ch", model_config=model.config,
                    control_names=["proximity", "valid", "gong"], git_commit="0" * 40, step=1,
                    state_dict=model.state_dict()), folder / "best.pt")
    ex.main(["--checkpoint", str(folder / "best.pt"), "--out", str(folder / "m.ts")])
    return model.eval(), folder / "m.ts"


@pytest.fixture
def live(exported):
    return torch.jit.load(str(exported[1]))


def controls(frames=150):
    g = torch.Generator().manual_seed(1)
    c = torch.rand(frames // 5, 3, generator=g).repeat_interleave(5, 0)
    c[:, 1] = (c[:, 1] > 0.2).float()
    c[:, 0] *= c[:, 1]
    c[:, 2] = 0
    c[[20, 90], 2] = 1
    return c


def test_nn_ar_abi(live):
    assert live.get_methods() == ["forward"] and live.get_attributes() == ["reset"]
    assert live.forward_params.tolist() == [3, 1, 1, 1] and live.sr == 48000
    assert live.reset_params.tolist() == [1] and live.get_reset() == 0
    assert live.set_reset(3) == 0 and live.get_reset() == 3
    names = dict(live.named_buffers())
    assert all("s_" + key in names for key in ex.STATE)


@pytest.mark.parametrize("sizes", [[64], [480], [512], [1024], [1, 37, 480, 1000, 513]])
def test_matches_eager_for_any_buffer_size(exported, live, sizes):
    c = controls()
    expected = ex.eager(exported[0], c)
    out = ex.stream(live, ex.as_signals(c), sizes)
    assert out.shape == expected.shape and expected.abs().max() > 1e-3
    assert (out - expected).abs().max() <= 1e-4


@pytest.mark.parametrize("sizes", [[64], [480], [512], [1024]])
@pytest.mark.parametrize("sample", [4800, 4801, 5119, 5120, 5279, 5280])
def test_one_sample_gong_is_never_missed(exported, live, sizes, sample):
    c = torch.zeros(30, 3)
    x = ex.as_signals(c)
    x[0, 2, sample] = 1
    c[-(-sample // 480), 2] = 1  # INTERFACE.md: frame ceil(sample / 480)
    assert (ex.stream(live, x, sizes) - ex.eager(exported[0], c)).abs().max() <= 1e-4


def test_held_gate_strikes_once(exported, live):
    c = torch.zeros(30, 3)
    x = ex.as_signals(c)
    x[0, 2, 4000:9000] = 1
    c[9, 2] = 1
    assert (ex.stream(live, x, [512]) - ex.eager(exported[0], c)).abs().max() <= 1e-4


def test_reset_restarts_the_take_outside_inference_mode(live):
    x = ex.as_signals(controls())
    first = ex.stream(live, x, [512])
    assert not torch.equal(ex.stream(live, x, [512]), first)
    ex.stream(live, x[:, :, :777], [777])  # stop in the middle of a frame
    live.set_reset(1)
    assert torch.equal(ex.stream(live, x, [512]), first)


def test_bad_input_does_not_poison_the_state(exported, live):
    c = torch.zeros(20, 3)
    c[:, 0], c[:, 1] = 1, 1
    x = ex.as_signals(c)
    x[0, 0, 480 * 5] = float("nan")
    x[0, 0, 480 * 6] = float("inf")
    c[5] = torch.tensor([0.0, 1, 0])
    assert (ex.stream(live, x, [512]) - ex.eager(exported[0], c)).abs().max() <= 1e-4


def test_noise_is_uniform_and_seeded():
    noise = ex.frame_noise(torch.arange(400), 0)[0]
    assert noise.min() >= -1 and noise.max() < 1
    assert abs(noise.mean()) < 0.01 and abs(noise.var() - 1 / 3) < 0.01
    assert abs((noise[1:] * noise[:-1]).mean()) < 0.01
    assert torch.equal(noise[4800:5280], ex.frame_noise(torch.tensor([10]), 0)[0])
    assert not torch.equal(noise, ex.frame_noise(torch.arange(400), 1)[0])


def test_cli_metadata_and_refusals(exported, tmp_path):
    path = exported[1]
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["ts_sha256"] == ex.hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = str(path.with_name("best.pt"))
    for out in (path, SCRIPT.parent / "x.ts", tmp_path / "x.pt"):
        with pytest.raises(SystemExit):
            ex.main(["--checkpoint", checkpoint, "--out", str(out)])
    with pytest.raises(ValueError):
        ex.LiveContact(ex.ContactModel(2))
