"""Development only. Attack Relay with inspection scripts that ignore delivery feedback."""
import csv
import sys

from .agents import Player
from .env import draw
from .run import interact


class Coverage(Player):
    def __init__(self, mode):
        super().__init__('script')
        self.mode = mode
        self.seen = {0}

    def inspect(self, o):
        willing = (self.mode == 'rush' or o.fee == 1
                   or (self.mode == 'depot' and 0 in (o.src, o.dst) and o.fee <= 4)
                   or (self.mode == 'early' and o.episode < 4))
        for i, x in enumerate((o.src, o.dst), 1):
            if willing and x not in self.seen:
                self.seen.add(x)
                return i
        return 0


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    scripts = ['cheap', 'rush', 'depot', 'early']
    controls = ['script', 'active', 'myopic', 'fixed', 'timed']
    writer.writerow(['n', 'i'] + scripts + controls)
    for n in [4, 6]:
        for i in range(500):
            key = f'dev/{n}/{i}'
            ordinary = draw(n, 12, 'even', key)
            constant = draw(n, 12, 'even', key, 4)
            scores = [interact(ordinary, Coverage(name)).total for name in scripts]
            scores.extend(interact(constant if name in ('fixed', 'timed') else ordinary,
                                   Player(name)).total for name in controls)
            writer.writerow([n, i] + scores)
