Lessons from earlier tasks:
- L1: When code must match its docstrings, check every function and every clause (each return case, each exception type) against the code, also after the visible tests pass. Visible tests cover only part of the contract, and one function can hold several bugs.
- L2: Keep the text the specification says to keep. Strip or normalise only what it says to strip: collapsing inner whitespace with split() and a join alters the data.
- L3: Implement each rule as written. When your output differs from an example, locate the clause you broke instead of adjusting constants until that one example agrees, and never introduce a special case the specification does not name.
- L4: A check that deliberately raises an exception exits non-zero: catch the exception inside the check and print the outcome. If one command gives the same result twice, follow it with an edit or with your final reply, never with that command again.
- L5: Test boundary inputs for every stated range: zero, negative numbers, input with no items, exact multiples.
