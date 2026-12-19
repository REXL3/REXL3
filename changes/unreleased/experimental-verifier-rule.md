## New features and improvements

- The runtime tree verifier has an explicit rule for the new top-level `experimental/` folder, where unsealed community
  recipes will live: it is never verified or released, it must be a real folder, and `runtimes/experimental` is
  refused so experimental recipes cannot sit among sealed trees. New tests prove that a sealed-tree violation beside an
  `experimental/` folder is still caught.
