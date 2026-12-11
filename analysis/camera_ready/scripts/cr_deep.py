"""Camera-ready check: the largest |phi| of any second- or third-hop candidate in the
30-stock main split (train, valid, test), which decides its strength bucket."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_common as C  # noqa: E402

S = C.load30_main()
out = {sp: float(np.abs(S[sp]["pot"][S[sp]["hop"] >= 2]).max()) for sp in ("train", "valid", "test")}
out["max_all"] = max(out.values())
C.save(out, "cr_deep.json")
print(out)
