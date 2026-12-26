import argparse
import hashlib
import math
import time
from dataclasses import dataclass

import torch
from torch import nn


# Mirrors samples/Nivara.Samples/Vdm/HashEmbeddingGenerator.cs (deterministic, no weights).
def hash_slot(token: str, size: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int(value % size)


def tokenize(text: str):
    token = []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            yield "".join(token)
            token.clear()
    if token:
        yield "".join(token)


def features(text: str):
    tokens = list(tokenize(text))
    for t in tokens:
        yield "tok:" + t
        if len(t) >= 3:
            for i in range(len(t) - 2):
                yield "ng:" + t[i : i + 3]
    for i in range(len(tokens) - 1):
        yield "bi:" + tokens[i] + "_" + tokens[i + 1]


def embed(text: str, dimensions: int = 384) -> torch.Tensor:
    vec = torch.zeros(dimensions, dtype=torch.float32)
    if not text or text.strip() == "":
        return vec
    for feat in features(text):
        slot = hash_slot(feat, dimensions)
        sign = 1.0 if (hash_slot("sign:" + feat, dimensions * 2) % 2 == 0) else -1.0
        vec[slot] += sign
    norm = torch.linalg.vector_norm(vec).item()
    if norm > 0:
        vec /= norm
    return vec


@dataclass
class Case:
    key: str
    option: str
    outcome: float
    text: str


SEEDS = [
    Case("acct-1", "account", 0.8, "I cannot sign in to my account password reset"),
    Case("acct-2", "account", 0.8, "locked out of account two factor auth"),
    Case("acct-3", "account", 0.7, "username not recognized login issue"),
    Case("bill-1", "billing", 1.0, "charged twice on my invoice payment"),
    Case("bill-2", "billing", 1.0, "refund for duplicate card charge"),
    Case("bill-3", "billing", 0.9, "billing address wrong on receipt"),
    Case("ship-1", "shipping", 0.8, "package not delivered tracking stuck"),
    Case("ship-2", "shipping", 0.8, "wrong item shipped to my address"),
    Case("ship-3", "shipping", 0.7, "delivery delayed missing box"),
]
OPTIONS = ["account", "billing", "shipping"]
QUERY = "I was billed twice and need a refund"


class VdmLinearChoiceHead(nn.Module):
    def __init__(self, dimensions: int, option_count: int):
        super().__init__()
        self.linear = nn.Linear(dimensions, option_count, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


HELD_OUT_KEYS = {"acct-3", "bill-3", "ship-3"}
TRAIN_CASES = [case for case in SEEDS if case.key not in HELD_OUT_KEYS]
HELD_OUT_CASES = [case for case in SEEDS if case.key in HELD_OUT_KEYS]
ABSTENTION_FLOOR = 0.5
NONE_LABEL = "none"


def train_head(cases, dimensions: int, epochs: int = 300, lr: float = 0.05, seed: int = 42, option_count: int | None = None):
    torch.manual_seed(seed)
    count = option_count if option_count is not None else len(OPTIONS)
    model = VdmLinearChoiceHead(dimensions, count)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.stack([embed(case.text, dimensions) for case in cases])
    y = torch.tensor([OPTIONS.index(case.option) for case in cases], dtype=torch.long)

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.item())
    return model, last_loss


def logits_for(model: VdmLinearChoiceHead, text: str, dimensions: int) -> list[float]:
    model.eval()
    with torch.no_grad():
        row = model(embed(text, dimensions).unsqueeze(0)).squeeze(0)
    return [float(value) for value in row]


def softmax(logits: list[float], temperature: float) -> list[float]:
    scaled = [value / temperature for value in logits]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


def predict_probs(model: VdmLinearChoiceHead, text: str, dimensions: int, temperature: float, labels: list[str], threshold: float | None):
    probs = softmax(logits_for(model, text, dimensions), temperature)
    best = max(range(len(probs)), key=lambda index: probs[index])
    confidence = probs[best]
    abstained = confidence < threshold if threshold is not None else False
    choice = labels[best]
    if abstained and NONE_LABEL in labels:
        choice = NONE_LABEL
    return choice, confidence, abstained, probs


def row_stats(logits: list[float], label: int, inverse_temperature: float):
    scaled = [value * inverse_temperature for value in logits]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    nll = math.log(total) + peak - logits[label] * inverse_temperature
    expected = sum((weight / total) * logits[index] for index, weight in enumerate(weights))
    return nll, expected - logits[label]


def fit_temperature(logit_rows: list[list[float]], labels: list[int]):
    def evaluate(inverse_temperature: float):
        nll = 0.0
        grad = 0.0
        for row, label in zip(logit_rows, labels):
            row_nll, row_grad = row_stats(row, label, inverse_temperature)
            nll += row_nll
            grad += row_grad
        count = len(labels)
        return nll / count, grad / count

    low = math.exp(-5.0)
    high = math.exp(5.0)
    at_low = evaluate(low)
    at_high = evaluate(high)
    at_one = evaluate(1.0)
    if not (at_low[1] < 0.0):
        inverse = low
    elif not (at_high[1] > 0.0):
        inverse = high
    else:
        left, right = low, high
        for _ in range(60):
            if right - left <= 1e-12 * (1.0 + left):
                break
            mid = 0.5 * (left + right)
            if evaluate(mid)[1] > 0.0:
                right = mid
            else:
                left = mid
        inverse = 0.5 * (left + right)

    candidate = evaluate(inverse)
    if not math.isfinite(candidate[0]) or not (candidate[0] < at_one[0]):
        return 1.0, at_one[0], at_one[0]
    return 1.0 / inverse, candidate[0], at_one[0]


def select_coverage_threshold(confidences: list[float], correct: list[bool], min_coverage: float):
    candidates = sorted({0.0, *confidences})
    best = None
    for threshold in candidates:
        answered = [(confidence, is_correct) for confidence, is_correct in zip(confidences, correct) if confidence >= threshold]
        coverage = len(answered) / len(confidences)
        if coverage + 1e-12 < min_coverage:
            continue
        accuracy = sum(1 for _, is_correct in answered if is_correct) / len(answered) if answered else 0.0
        if (
            best is None
            or accuracy > best["accuracy"] + 1e-12
            or (abs(accuracy - best["accuracy"]) <= 1e-12 and threshold > best["threshold"] + 1e-12)
        ):
            best = {"threshold": threshold, "accuracy": accuracy, "coverage": coverage, "answered": len(answered)}
    return best


def calibration_diagnostics(probabilities: list[list[float]], labels: list[int], threshold: float, bin_count: int = 10):
    answered = []
    for probs, label in zip(probabilities, labels):
        best = max(range(len(probs)), key=lambda index: probs[index])
        if probs[best] < threshold:
            continue
        brier = sum((probability - (1.0 if index == label else 0.0)) ** 2 for index, probability in enumerate(probs))
        answered.append((probs[best], best == label, probs[label], brier))

    count = len(answered)
    coverage = count / len(labels) if labels else 0.0
    accuracy = sum(1 for _, is_correct, _, _ in answered if is_correct) / count if count else 0.0
    brier = sum(item[3] for item in answered) / count if count else 0.0
    mean_nll = sum(-math.log(max(item[2], 1e-12)) for item in answered) / count if count else 0.0
    ece = 0.0
    bins = []
    for bin_index in range(bin_count):
        start = bin_index / bin_count
        end = (bin_index + 1) / bin_count
        members = []
        for confidence, is_correct, _, _ in answered:
            in_bin = confidence >= start and (confidence <= end if bin_index == bin_count - 1 else confidence < end)
            if in_bin:
                members.append((confidence, is_correct))
        if not members:
            continue
        mean_confidence = sum(item[0] for item in members) / len(members)
        bin_accuracy = sum(1 for _, is_correct in members if is_correct) / len(members)
        ece += (len(members) / count) * abs(mean_confidence - bin_accuracy)
        bins.append((start, end, len(members), mean_confidence, bin_accuracy))
    return {
        "examples": len(labels),
        "answered": count,
        "coverage": coverage,
        "accuracy": accuracy,
        "ece": ece,
        "brier": brier,
        "mean_nll": mean_nll,
        "bins": bins,
    }


def run_demo(dimensions: int):
    model, loss = train_head(TRAIN_CASES, dimensions)
    held_logits = [logits_for(model, case.text, dimensions) for case in HELD_OUT_CASES]
    held_labels = [OPTIONS.index(case.option) for case in HELD_OUT_CASES]
    temperature, nll, baseline_nll = fit_temperature(held_logits, held_labels)
    held_probs = [softmax(row, temperature) for row in held_logits]
    confidences = [max(probs) for probs in held_probs]
    correct = [probs.index(max(probs)) == label for probs, label in zip(held_probs, held_labels)]
    selection = select_coverage_threshold(confidences, correct, 1.0 / len(HELD_OUT_CASES))
    threshold = ABSTENTION_FLOOR
    applied = False
    if selection is not None and selection["threshold"] > 0.0:
        threshold = selection["threshold"]
        applied = True
    diagnostics = calibration_diagnostics(held_probs, held_labels, threshold)

    print("=== NivaraVdm Python reference (PyTorch) ===")
    print("workload comparison only: full-batch Adam and torch.manual_seed(42) are not Nivara weightSeed 1")
    print(f"embedder: hash dims={dimensions}  torch_seed=42")
    print(f"train: examples={len(TRAIN_CASES)} epochs=300 lr=0.05 last_loss={loss:.6f}")
    print(f"temperature: T={temperature:.6f} examples={len(HELD_OUT_CASES)} nll={nll:.6f} baselineNll={baseline_nll:.6f} applied=True")
    selected = "null" if selection is None else f"{selection['threshold']:.3f}"
    print(f"threshold: found={selection is not None} applied={applied} selected={selected} active={threshold:.3f}")
    print(
        "diagnostics: "
        f"examples={diagnostics['examples']} answered={diagnostics['answered']} "
        f"coverage={diagnostics['coverage']:.3f} answeredAccuracy={diagnostics['accuracy']:.3f} "
        f"ece={diagnostics['ece']:.6f} brier={diagnostics['brier']:.6f} meanNll={diagnostics['mean_nll']:.6f}"
    )
    print("diagnostics are not a certification")
    choice, confidence, abstained, probs = predict_probs(model, QUERY, dimensions, temperature, OPTIONS, threshold)
    print(f"query: \"{QUERY}\"")
    print(f"choice: {choice} confidence={confidence:.3f} abstained={abstained} calibrated=True threshold={threshold:.3f}")
    for opt, probability in zip(OPTIONS, probs):
        print(f"  - {opt}: {probability:.3f}")
    print("held-out:")
    for case in HELD_OUT_CASES:
        held_choice, held_confidence, held_abstained, _ = predict_probs(model, case.text, dimensions, temperature, OPTIONS, threshold)
        print(f"  {case.key}: {held_choice} confidence={held_confidence:.3f} abstained={held_abstained} label={case.option}")

    none_labels = OPTIONS + [NONE_LABEL]
    none_model, _ = train_head(TRAIN_CASES, dimensions, option_count=len(none_labels))
    none_choice, none_confidence, none_abstained, none_probs = predict_probs(
        none_model, QUERY, dimensions, 1.0, none_labels, 1.0)
    print("with-none (not the comparison head; threshold 1.0 forces a refusal):")
    print(f"choice: {none_choice} confidence={none_confidence:.3f} abstained={none_abstained} calibrated=False threshold=1.000")
    for opt, probability in zip(none_labels, none_probs):
        print(f"  - {opt}: {probability:.3f}")


def run_benchmark(dimensions: int, warmup: int, iters: int):
    # Matches the C# benchmark, not the calibrated demo: nine examples, uncalibrated, no threshold.
    for _ in range(warmup):
        model, _ = train_head(SEEDS, dimensions)
        predict_probs(model, QUERY, dimensions, 1.0, OPTIONS, None)

    samples_ms = []
    for _ in range(iters):
        sw = time.perf_counter()
        model, _ = train_head(SEEDS, dimensions)
        predict_probs(model, QUERY, dimensions, 1.0, OPTIONS, None)
        samples_ms.append((time.perf_counter() - sw) * 1000.0)

    samples_ms.sort()
    median = samples_ms[len(samples_ms) // 2]
    mean = sum(samples_ms) / len(samples_ms)
    print("=== NivaraVdm Python reference benchmark (PyTorch) ===")
    print("workload: embed 9 labeled cases + train linear head (300 epochs, lr=0.05, Adam, CE, uncalibrated) + embed query + predict")
    print(f"dims={dimensions} warmup={warmup} iters={iters}")
    print(f"median={median:.3f} ms  mean={mean:.3f} ms  min={samples_ms[0]:.3f} ms  max={samples_ms[-1]:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description="NivaraVdm PyTorch reference (hash embedder + linear choice head).")
    parser.add_argument("mode", nargs="?", default="demo", choices=["demo", "benchmark"])
    parser.add_argument("--dims", type=int, default=384)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(args.dims, args.warmup, args.iters)
    else:
        run_demo(args.dims)


if __name__ == "__main__":
    main()

