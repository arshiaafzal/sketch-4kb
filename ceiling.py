"""How much does the beginning of a drawing tell about its category? A CNN trained only for that (never used by the programs)."""
import sys
from refine import *; from judge import net
import torch.nn.functional as F
dev, cats = sys.argv[1], {"3": CAT3, "10": CATS}[sys.argv[2]]; bk, bv = Bank(cats, dev, n=60000), Bank(cats, dev, "valid", 2500); f = net("fast").to(dev); opt = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=.02); N = 3000; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=N); FR = torch.tensor(FRACS, device=dev)
for t in range(N):
    b = bk.batch(torch.randint(0, len(bk.X), (768,), device=dev), FR[torch.randint(0, 3, (768,), device=dev)]); loss = F.cross_entropy(f(raster_fast(b.O, b.MO)), b.y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
f.eval()
with torch.no_grad():
    for q in FRACS: b = bv.batch(torch.arange(len(bv.X), device=dev), torch.full((len(bv.X),), q, device=dev)); print(sys.argv[2], "categories, ink", q, "CNN guesses category right", round(float(torch.cat([(f(raster_fast(b.O[a], b.MO[a])).argmax(1) == b.y[a]).float() for a in torch.arange(len(bv.X), device=dev).split(1000)]).mean()), 3), flush=True)
