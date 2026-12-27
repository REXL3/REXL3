## New features and improvements

- The `community-cpu` check now runs a maintainer's pull request with the tests that pull request brings. It ran the older tests of `main` against the new code, so an engine update could not compile there and the check was red for reasons that said nothing about the change. Every other pull request still runs with the tests, fixtures and settings of `main` (#271).
