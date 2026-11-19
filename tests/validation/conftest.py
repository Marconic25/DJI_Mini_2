import pytest

from mini2sim.validation.synthetic_study import run_study

#: validation flight length of the fast tests [s] (the full flight is 138 s)
FAST_VAL_S = 48.0


@pytest.fixture(scope="session")
def fast_study():
    """Reduced identification plan + the first 48 s of the validation flight (clean and noisy)."""
    return run_study("reduced", val_duration=FAST_VAL_S)


@pytest.fixture(scope="session")
def ident_replays(fast_study):
    """Noisy held-out log replayed with the identified parameters and wind (20 s windows)."""
    from mini2sim.validation.replay import replay

    log = fast_study.val_logs["noisy"]
    return {
        h: replay(log, fast_study.params["noisy"], fast_study.wind["noisy"], window_s=h)
        for h in (20.0,)
    }
