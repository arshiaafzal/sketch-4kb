# The prompt rules

The rules given to Claude Opus 5.6 to build this, shortened:

1. **Find an algorithm.** Do not just train a neural network. Look for the mathematics of how people sketch.
2. **Let the data speak.** Discover rules from the drawings (symbolic regression, evolution, geometry, Fourier, symmetry) instead of only hand-writing them.
3. **Count every byte.** Size is code plus every learned number.
4. **Hide nothing.** No learned information in outside libraries or lookup tables.
5. **Test on drawings it never saw,** cut at 25%, 50% and 75%.
6. **Measure more than one thing:** next stroke, shape, whether people's categories are still recognisable, and how it looks.
7. **Compare honestly** with Sketch-RNN and with simple geometry.
8. **Work at fixed sizes:** 128 bytes, 256 bytes, 1 KB, 4 KB, 16 KB.
9. **Loop:** propose, build, test, mutate, compress. Keep the best program at every size.
10. **Ship something to play with:** one standalone program and a canvas where a person starts and the program finishes.

One correction along the way mattered most: *start fresh, and write code for it, not simply an RNN.*

## How well were they kept?

- Rule 1: there is no network inside the programs, but learning was used. The stored figures were tuned with gradient descent and evolution, with neural networks as judges.
- Rule 2: the 128-byte cat, face, bicycle and three-category programs are hand-written, because the formula search failed at that size.
- Rule 4: the programs do hold stored figures. They are inside the file and counted.
