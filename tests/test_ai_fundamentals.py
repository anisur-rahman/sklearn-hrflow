# Automated tests for the Module 02 examples: the rule-based leave approval
# (src/rule_based_ai.py) and the artificial neuron (src/artificial_neuron.py).
#
# pytest finds files named test_*.py and runs every function starting with
# test_. Each test calls a function with known inputs and uses assert to check
# the result; if the assert is False, the test fails.
#
# Run with:  uv run pytest -v
# (pythonpath = ["."] in pyproject.toml lets "from src..." imports work.)
#
# Note: importing a src/ file runs the whole file, including its demo
# print() lines. pytest captures that output, so it doesn't show.

from src.artificial_neuron import artificial_neuron
from src.rule_based_ai import evaluate_leave_request


# Rule 4: 3 days requested, 15 available, not more than 5 -> approved.
def test_leave_approval():
    result = evaluate_leave_request(15, 3)

    assert result == "Approved"


# Rule 2: 10 days requested but only 5 available -> rejected.
def test_leave_rejection():
    result = evaluate_leave_request(5, 10)

    assert result == "Rejected: Insufficient leave balance"


# Rule 3: 7 days is within the balance of 15 but more than 5 -> manager.
def test_manager_approval():
    result = evaluate_leave_request(15, 7)

    assert result == "Manager approval required"


# Rule 1: 0 days isn't a real request -> invalid.
def test_invalid_leave_request():
    result = evaluate_leave_request(15, 0)

    assert result == "Invalid request"


# Positive weighted sum passes through ReLU unchanged:
# (20 * 2) + (5 * 4) + 10 = 40 + 20 + 10 = 70 -> relu(70) = 70
def test_artificial_neuron():
    result = artificial_neuron(20, 5, 2, 4, 10)

    assert result == 70


# Negative weighted sum is turned into 0 by ReLU:
# (1 * -2) + (1 * -3) + 0 = -5 -> relu(-5) = 0
def test_negative_neuron_output():
    result = artificial_neuron(1, 1, -2, -3, 0)

    assert result == 0
