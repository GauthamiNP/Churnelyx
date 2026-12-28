"""Turn churn probabilities into a decision about who to contact."""
from dataclasses import dataclass

import numpy as np

HIGH, MEDIUM = 0.5, 0.2


def risk_band(p: float) -> str:
    return "High" if p >= HIGH else "Medium" if p >= MEDIUM else "Low"


@dataclass(frozen=True)
class Campaign:
    """Example figures, NOT from the dataset (it has no revenue). Use your own."""
    offer_cost: float = 10.0       # cost of contacting one customer with an offer
    customer_value: float = 150.0  # profit kept when a leaving customer stays
    success_rate: float = 0.30     # share of leaving customers the offer wins back

    @property
    def threshold(self) -> float:
        """Contact a customer when the expected gain exceeds the offer's cost."""
        return self.offer_cost / (self.success_rate * self.customer_value)

    def profit(self, churned, contacted) -> float:
        churned, contacted = np.asarray(churned, bool), np.asarray(contacted, bool)
        saved = (churned & contacted).sum() * self.success_rate * self.customer_value
        return float(saved - contacted.sum() * self.offer_cost)


def simulate(campaign: Campaign, risk, churned, complained) -> dict:
    """Replay a campaign on past customers whose outcome is known."""
    risk, churned = np.asarray(risk), np.asarray(churned, bool)
    contacted = risk >= campaign.threshold
    ranked = churned[np.argsort(-risk, kind="stable")]
    sizes = np.unique(np.linspace(0, len(risk), 51).round().astype(int))
    found = np.r_[0, ranked.cumsum()][sizes]
    gain = campaign.success_rate * campaign.customer_value
    return {
        "cutoff": campaign.threshold,
        "customers": len(risk),
        "contacted": int(contacted.sum()),
        "leavers": int(churned.sum()),
        "leavers_reached": int((churned & contacted).sum()),
        "expected_saved": float((churned & contacted).sum() * campaign.success_rate),
        "profit": {
            "model": campaign.profit(churned, contacted),
            "complained": campaign.profit(churned, complained),
            "everyone": campaign.profit(churned, np.ones(len(risk))),
        },
        "curve": [
            {"contacted": int(n), "profit": float(f * gain - n * campaign.offer_cost)}
            for n, f in zip(sizes, found)
        ],
    }


def capture_at(churned, probability, share: float) -> float:
    """Share of all churners found when contacting the riskiest `share` of customers."""
    churned = np.asarray(churned)
    top = np.argsort(-np.asarray(probability), kind="stable")[: round(len(churned) * share)]
    return float(churned[top].sum() / churned.sum())
