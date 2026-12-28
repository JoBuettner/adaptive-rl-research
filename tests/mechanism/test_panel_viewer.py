import json
import shutil
import subprocess
import unittest

try:
    from mechanism.panel.exact import Census
    from mechanism.panel.viewer import render
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    raise unittest.SkipTest("run mechanism/setup.sh for the census") from None


class PanelViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = render().split("<script>", 1)[1].split("</script>", 1)[0]

    def test_examples(self):
        data, _ = json.JSONDecoder().raw_decode(self.solver.split("const D=", 1)[1])
        left, right = data["long"]
        self.assertEqual(left["steps"][:8], right["steps"][:8])
        self.assertEqual(left["steps"][8], ["READ EF", "11", 0, 52])
        self.assertEqual(right["steps"][8], ["READ EF", "11", 1, 16])
        self.assertEqual(left["values"]["AB at 11"], 39)
        self.assertEqual(right["values"]["DE at 10"], 16)
        self.assertEqual(len(data["panels"]), 64)
        self.assertEqual(len(data["curves"]), 15)
        a, b = (data["examples"][k] for k in ("same", "novel"))
        self.assertEqual(a[:2], b[:2])
        self.assertEqual([a[2], b[2]], [[0, "READ AB", 1], [0, "READ AB", 0]])
        self.assertEqual(a[3], b[3])
        self.assertNotEqual(a[4], b[4])
        self.assertEqual([a[-1], b[-1]], [[1, "PRODUCE", 1], [1, "PRODUCE", 0]])

    @unittest.skipUnless(shutil.which("node"), "optional check uses Node.js")
    def test_browser_planner(self):
        # The lab branches on physical actions. Compare its best attainable
        # counts to the Python solver that compresses dial changes into tests.
        script = self.solver + """
        let ids = [D.panels];
        for(let q=0;q<8;q++){
          const all = new Set(ids.map(node));
          for(const xs of ids)for(const bit of [0,1]){
            const subset=xs.filter(t=>t.read[q]===bit);
            if(subset.length)all.add(node(subset));
          }
          ids=[...all].map(n=>n.systems);
        }
        for(const xs of ids) {
          const values=[0,1,2,3].map(p=>Array.from({length:18},(_,h)=>best(node(xs),p,h)));
          console.log(JSON.stringify([xs.map(t=>t.id),values]));
        }
        """
        raw = subprocess.check_output(["node"], input=script, text=True, timeout=30)
        census = Census(True)
        self.assertEqual(len(raw.splitlines()), 1733)
        for line in raw.splitlines():
            ids, values = json.loads(line)
            b = sum(1 << i for i in ids)
            for xy, v in enumerate(values):
                self.assertEqual(v, census.value(b, xy).tolist(), (ids, xy))
