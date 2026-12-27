import unittest

from relay.controls import instance
from relay.run import interact
from relay.ticket import Reserve, contrast, first_pair


class Tickets(unittest.TestCase):
    def test_matched_burn(self):
        for i in range(20):
            key = f'test/{i}'
            world = instance((0, 1, 2, 0, 1), key)
            record = interact(world, Reserve())
            self.assertEqual(record.scans[0], '0')
            self.assertGreaterEqual(record.scans.count('0'), 11)
            self.assertEqual(contrast(world, key, 'pair')['immediate'], -1)
            src, dst = first_pair(4, key)
            self.assertEqual(len({src, dst, 0}), 3)
