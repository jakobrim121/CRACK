"""An earlier pulse front can flag an interaction even if only one ring is visible."""

from ..selection.clockside_rules import tests


def update(sp, prior, fit):
    if sp == "muon":
        return
    early = bool(sp == "pion" and fit and tests(fit).get("all_signal"))
    return dict(
        supported=bool(prior["supported"] or early),
        strict=bool(prior["strict"] or early),
        prompt=early,
    )
