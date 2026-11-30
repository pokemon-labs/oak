from typing import Dict, Sequence, Tuple

import numpy as np

__all__ = ["Player", "Solver"]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class Player:

    def __init__(self, actions: Sequence[int], omega: Sequence[float], tol=1e-3):
        if len(actions) != len(omega):
            raise ValueError("actions and omega must have the same length")
        if len(actions) == 0:
            raise ValueError("a player needs at least one type")
        if any(k < 1 for k in actions):
            raise ValueError("every type needs at least one action")
        if any(p < 0 for p in omega) or abs(sum(omega) - 1) > tol:
            raise ValueError("omega must be a probability distribution")
        self.n = len(actions)
        self.K = max(actions)
        self.actions = np.array(actions)
        self.omega = np.array(omega, dtype=float)
        self.mask = np.arange(self.K) < self.actions[:, None]

    def logits(self) -> np.ndarray:
        return np.where(self.mask, 0.0, -np.inf)

    def uniform(self) -> np.ndarray:
        return softmax(self.logits())


class Solver:

    def __init__(
        self, p1: Player, p2: Player, payoffs: Dict[Tuple[int, int], np.ndarray]
    ):
        self.p1 = p1
        self.p2 = p2
        self.payoffs = payoffs
        self.omega = np.outer(p1.omega, p2.omega)[..., None]
        self.batched_payoffs = np.zeros((p1.n, p2.n, p1.K, p2.K))
        for i in range(p1.n):
            for j in range(p2.n):
                m = np.asarray(payoffs[i, j], dtype=float)
                shape = (p1.actions[i], p2.actions[j])
                if m.shape != shape:
                    raise ValueError(
                        f"payoffs[{i}, {j}] has shape {m.shape}, expected {shape}"
                    )
                self.batched_payoffs[i, j, : shape[0], : shape[1]] = m

    def returns(
        self, p1_policies: np.ndarray, p2_policies: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        p1_returns = np.einsum("ijmn,jn->ijm", self.batched_payoffs, p2_policies)
        p2_returns = -np.einsum("im,ijmn->ijn", p1_policies, self.batched_payoffs)
        return p1_returns, p2_returns

    def run(self, iterations: int, lr: float = 1.0, lr_decay: float = 1.0):
        if iterations < 1:
            raise ValueError("iterations must be positive")
        p1_logits, p2_logits = self.p1.logits(), self.p2.logits()
        p1_total = np.zeros_like(p1_logits)
        p2_total = np.zeros_like(p2_logits)

        for _ in range(iterations):
            p1_policies = softmax(p1_logits)
            p2_policies = softmax(p2_logits)
            p1_total += p1_policies
            p2_total += p2_policies
            p1_returns, p2_returns = self.returns(p1_policies, p2_policies)
            p1_payoffs = np.einsum("im,ijm->ij", p1_policies, p1_returns)[..., None]
            p1_advantages = p1_returns - p1_payoffs
            p2_advantages = p2_returns + p1_payoffs
            p1_logits += lr * np.sum(p1_advantages * self.omega, axis=1)
            p2_logits += lr * np.sum(p2_advantages * self.omega, axis=0)
            lr *= lr_decay

        return (
            p1_total / iterations,
            p2_total / iterations,
            p1_policies,
            p2_policies,
        )

    def best_response_values(
        self, p1_policies: np.ndarray, p2_policies: np.ndarray
    ) -> Tuple[float, float]:
        p1_returns, p2_returns = self.returns(p1_policies, p2_policies)
        p1_options = np.sum(self.omega * p1_returns, axis=1)
        p2_options = np.sum(self.omega * p2_returns, axis=0)
        p1_best = np.where(self.p1.mask, p1_options, -np.inf).max(axis=1).sum()
        p2_best = np.where(self.p2.mask, p2_options, -np.inf).max(axis=1).sum()
        return float(p1_best), float(p2_best)

    def expl(self, p1_policies: np.ndarray, p2_policies: np.ndarray) -> float:
        return sum(self.best_response_values(p1_policies, p2_policies))

    def reward(self, p1_policies: np.ndarray, p2_policies: np.ndarray) -> float:
        r = np.einsum("im,ijmn,jn->ij", p1_policies, self.batched_payoffs, p2_policies)
        return float(np.sum(r * self.omega[..., 0]))
