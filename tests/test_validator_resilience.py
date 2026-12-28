"""The v5 validator loop and startup never hang or die on telemetry and lookups that weights do not need.

detection/base/*.py import bittensor, torch and wandb; these tests lift single methods out by their source (ast)
and run them against stubs, so they need none of those."""

import ast
import os
import types

_BASE = os.path.join(os.path.dirname(__file__), "..", "detection", "base")


def _method(fname, cls, name, **globs):
    tree = ast.parse(open(os.path.join(_BASE, fname)).read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == name:
                    mod = ast.Module(body=[f], type_ignores=[])
                    ns = dict(globs)
                    exec(compile(mod, fname, "exec"), ns)
                    return ns[name]
    raise LookupError(name)


class _Log:
    def __init__(self):
        self.msgs = []

    def __getattr__(self, level):
        return lambda *a, **k: self.msgs.append((level, a))


def _bt():
    return types.SimpleNamespace(logging=_Log())


def test_parse_versions_has_a_timeout_and_survives_a_network_error():
    seen = {}

    def get(url, **kw):
        seen.update(kw)
        raise TimeoutError("stalled")

    requests = types.SimpleNamespace(get=get)
    f = _method("neuron.py", "BaseNeuron", "parse_versions", requests=requests, bt=_bt(), version_url="u",
                re=__import__("re"))
    self = types.SimpleNamespace()
    f(self)  # no raise
    assert seen.get("timeout"), "requests.get without a timeout can block the loop thread for good"
    assert self.version == "10.0.0"


def test_init_survives_wandb_and_stake_rpc_failures():
    src = open(os.path.join(_BASE, "validator.py")).read()
    tree = ast.parse(src)
    init = next(f for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BaseValidatorNeuron"
                for f in n.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
    # every call of new_wandb_run / update_has_enough_stake in __init__ sits inside a try
    guarded = set()
    for node in ast.walk(init):
        if isinstance(node, ast.Try):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr in ("new_wandb_run", "update_has_enough_stake",
                                                                    "load_state"):
                    guarded.add(id(sub))
    calls = [n for n in ast.walk(init) if isinstance(n, ast.Attribute)
             and n.attr in ("new_wandb_run", "update_has_enough_stake", "load_state")]
    assert calls and all(id(c) in guarded for c in calls)


def test_update_has_enough_stake_keeps_the_last_values_on_an_rpc_error():
    import numpy as np

    class T(list):
        pass

    def zeros(n, dtype=None):
        return T([0.0] * n)

    def ones(n, dtype=None):
        return T([1.0] * n)

    torch = types.SimpleNamespace(zeros=zeros, ones=ones, float32=None)
    f = _method("validator.py", "BaseValidatorNeuron", "update_has_enough_stake", torch=torch, np=np, bt=_bt())

    def boom(ck):
        raise ConnectionError("rpc")

    self = types.SimpleNamespace(hotkeys=["a", "b"], has_enough_stake=T([1.0, 0.0]),
                                 metagraph=types.SimpleNamespace(coldkeys=["c1", "c2"]),
                                 subtensor=types.SimpleNamespace(get_stake_info_for_coldkey=boom),
                                 config=types.SimpleNamespace(netuid=32, neuron=types.SimpleNamespace(min_alpha_amount=1)))  # noqa: E501
    f(self)  # no raise
    assert self.has_enough_stake == [1.0, 0.0]
    self.hotkeys = ["a", "b", "c"]  # grew: sized to the metagraph
    f(self)
    assert len(self.has_enough_stake) == 3


def test_log_weights_starts_a_run_when_wandb_was_down_at_startup():
    started = []

    def new_run():
        started.append(1)
        self.wandb_run = types.SimpleNamespace(log=lambda *a, **k: started.append("log"), finish=lambda: None)

    f = _method("validator.py", "BaseValidatorNeuron", "log_weights", json=__import__("json"),
                MAX_RUN_STEPS_PER_WANDB_RUN=1000)
    block = types.SimpleNamespace(item=lambda: 5)
    self = types.SimpleNamespace(wandb_run=None, step=3, metagraph=types.SimpleNamespace(block=block),
                                 new_wandb_run=new_run, competition_status={},
                                 keypair=types.SimpleNamespace(sign=lambda b: b"\x01"))
    f(self)
    assert started == [1, "log"]


def test_resync_after_the_metagraph_grew_twice_does_not_raise():
    import copy

    import numpy as np

    torch = types.SimpleNamespace(zeros=lambda n, dtype=None: np.zeros(n), ones=lambda n, dtype=None: np.ones(n),
                                  float32=None)
    f = _method("validator.py", "BaseValidatorNeuron", "resync_metagraph", torch=torch, copy=copy, bt=_bt())

    class MG:
        def __init__(self, hotkeys, axons):
            self.hotkeys, self.axons, self.n = list(hotkeys), list(axons), len(hotkeys)

        def sync(self, subtensor=None):
            nxt = self.queue.pop(0)
            self.hotkeys, self.axons, self.n = nxt.hotkeys, nxt.axons, nxt.n

    hk = [f"h{i}" for i in range(4)]
    mg = MG(hk, list(range(4)))
    mg.queue = [MG(hk + ["h4", "h5"], list(range(6))), MG(hk + ["h4", "x5"], list(range(6, 12)))]
    self = types.SimpleNamespace(metagraph=mg, hotkeys=list(hk), scores=np.zeros(4), counter=np.zeros(4),
                                 default_score_value=0, subtensor=None, update_has_enough_stake=lambda: None)
    f(self)
    f(self)  # the second resync after growth indexed past the counter
    assert len(self.counter) == 6 and len(self.scores) == 6 and self.hotkeys[-1] == "x5"
    assert self.counter[5] == 0 and self.counter[0] == 2


def test_save_state_writes_beside_the_file_then_renames(tmp_path):
    """A kill or a full disk during the write left a truncated state.pt that crashed every start."""
    written = []

    def save(obj, path):
        written.append(path)
        open(path, "wb").write(b"new")

    torch = types.SimpleNamespace(save=save)
    f = _method("validator.py", "BaseValidatorNeuron", "save_state", torch=torch, bt=_bt(), os=os)
    (tmp_path / "state.pt").write_bytes(b"old")
    self = types.SimpleNamespace(step=1, scores=[0.0], hotkeys=["a"],
                                 config=types.SimpleNamespace(neuron=types.SimpleNamespace(full_path=str(tmp_path))))
    f(self)
    assert written == [str(tmp_path / "state.pt.tmp")] and (tmp_path / "state.pt").read_bytes() == b"new"
    assert not (tmp_path / "state.pt.tmp").exists()


def test_set_weights_never_depends_on_the_mev_protection_environment():
    """bittensor reads its mev_protection default from BT_MEV_PROTECTION; with it on and wait_for_inclusion=False,
    set_weights returns an error without submitting, every round."""
    tree = ast.parse(open(os.path.join(_BASE, "validator.py")).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "set_weights" and isinstance(n.func.value, ast.Attribute)
             and n.func.value.attr == "subtensor"]
    assert calls
    for c in calls:
        kw = {k.arg: k.value for k in c.keywords}
        assert isinstance(kw.get("mev_protection"), ast.Constant) and kw["mev_protection"].value is False
