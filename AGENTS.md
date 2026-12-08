# Repository instructions

## Keep testing lean

The user explicitly requested removing about 90% of the automated tests and
keeping only the important ones. The suite was reduced from 33 tests to 3.
Preserve this preference in future work.

- Keep only high-value automated checks protecting core simulation rules or
  saved user data. The retained checks cover map round trips, collision/ray
  geometry, and detector fuel consumption/death.
- Do not add tests by default for each feature, small fix, or reversible UI
  change. Use a focused manual or smoke check when appropriate.
- Add or replace an automated test when the user asks, or when a material
  correctness/data-loss risk warrants one. Prefer improving an existing check
  over growing the suite.
- Avoid tests for default constants, trivial validation, exact widget positions,
  or implementation details. Do not restore the removed suite by bundling many
  unrelated checks into a few large test methods.
- Run the smallest relevant retained check. Do not repeatedly run or broaden
  checks after they pass unless further changes or failures justify it.
- Explicit user requests for additional testing take precedence.
