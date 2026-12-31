import unittest
from types import SimpleNamespace

from adaptive_mbt.policy import Policy


def request(left):
    return SimpleNamespace(num_prompt_tokens=65536, num_computed_tokens=65536 - left)


D = request(0)
P = request(1)


class PolicyTests(unittest.TestCase):
    def test_count(self):
        cases = [
            ([], [P, P], [], False),
            ([P, P, P], [P], [P], False),
            ([D, D], [], [], False),
            ([D, P], [], [], False),
            ([D, P, P], [], [], True),
            ([P, P, D], [], [], True),
            ([P, request(-2)], [P], [], True),
            ([D], [P], [P], True),
            ([D], [D, P], [D], False),
        ]
        for running, waiting, skipped, expected in cases:
            for name in ("ppas", "ppas+"):
                self.assertEqual(
                    Policy(name, 256).under_pressure(running, waiting, skipped),
                    expected,
                )

    def test_plus_threshold(self):
        plus = Policy("ppas+", 256, 32768)
        big = request(32768)
        self.assertFalse(Policy("ppas", 256).under_pressure([D, D, big], [], []))
        self.assertFalse(plus.under_pressure([D, D, request(32767)], [], []))
        self.assertFalse(plus.under_pressure([D, big], [], []))
        self.assertFalse(plus.under_pressure([D, D], [big], []))
        self.assertTrue(plus.under_pressure([big, D, D], [], []))

    def test_short_circuit(self):
        def queue():
            yield P
            raise AssertionError("unnecessary queue scan")

        policy = Policy("ppas", 256)
        self.assertTrue(policy.under_pressure([D, P], queue(), []))
        self.assertFalse(policy.under_pressure([P], queue(), []))
