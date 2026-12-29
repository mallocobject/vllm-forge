import unittest
from itertools import product

from src.control.decode_slots import DecodeSlots
from src.data import Sequence


class DecodeSlotsTest(unittest.TestCase):
    def test_preview_and_commit_for_every_four_row_exit_pattern(self):
        # Include identical inputs. Ownership follows request identity.
        requests = [Sequence([7], block_size=4) for _ in range(8)]
        for mask, waiting in product(range(16), range(5)):
            with self.subTest(mask=mask, waiting=waiting):
                slots = DecodeSlots()
                for seq in requests[: 4 + waiting]:
                    slots.enqueue(seq)
                slots.fill(4)
                initial = requests[:4]
                ready = requests[4 : 4 + waiting]
                sources = [i for i in range(4) if not mask & (1 << i)]
                survivors = [initial[i] for i in sources]
                plan = slots.plan_replacements(4, survivors, sources)
                self.assertEqual(slots.active, initial)
                self.assertEqual(list(slots.ready), ready)
                self.assertEqual(
                    [slots.slot_of(seq) for seq in initial], list(range(4))
                )

                admitted = min(4 - len(survivors), waiting)
                self.assertEqual(
                    [seq for seq in plan.sequences if seq in ready], ready[:admitted]
                )
                self.assertCountEqual(plan.sequences, survivors + ready[:admitted])
                for seq, source in zip(plan.sequences, plan.source_rows, strict=True):
                    if seq in ready:
                        self.assertEqual(source, -1)
                    else:
                        self.assertIs(initial[source], seq)

                for seq in initial:
                    if seq not in survivors:
                        slots.remove(seq, replace=False)
                slots.commit(plan.sequences)
                self.assertEqual(slots.active, plan.sequences)
                self.assertEqual(list(slots.ready), ready[admitted:])
                self.assertEqual(len(slots), len(survivors) + waiting)
                for seq in requests:
                    row = slots.active.index(seq) if seq in slots.active else None
                    self.assertEqual(slots.slot_of(seq), row)

    def test_commit_skips_unexpected_retirement_and_keeps_fifo(self):
        slots = DecodeSlots()
        a, b, c, d, e = [Sequence([i], block_size=4) for i in range(5)]
        for seq in (a, b, c, d, e):
            slots.enqueue(seq)
        slots.fill(3)
        plan = slots.plan_replacements(3, [a, c], [0, 2])
        self.assertEqual(plan.sequences, [a, d, c])
        slots.remove(b, replace=False)
        slots.remove(a, replace=False)  # Unexpected EOS after submission.
        slots.commit(plan.sequences)
        self.assertEqual(slots.active, [d, c])
        self.assertEqual(list(slots.ready), [e])
        self.assertEqual(slots.slot_of(d), 0)
        self.assertEqual(slots.slot_of(c), 1)
        self.assertIsNone(slots.slot_of(a))
