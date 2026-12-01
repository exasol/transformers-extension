# 5.3.0 - 2026-12-01

## Summary

This release drops support for Python 3.10, added support for Python 3.14, fixes vulnerabilities by updating dependencies incl. PTB from version 10 to 14, incl. updates to the GitHub workflows and simplifying the workflows by engaging the new PTB option `--paths` to execute only selected integration tests.

## Breaking Changes

This release drops support for Python 3.10.

## Refactorings

* #429: Removed support for Python 3.10, added support for Python 3.14, and updated to exasol-toolbox version 12.0.0

## Dependency Updates

### `main`

* Updated dependency `exasol-bucketfs:2.3.0` to `2.3.1`
* Updated dependency `exasol-python-extension-common:0.16.0` to `1.0.0`
* Updated dependency `torch:2.14.0` to `2.14.1`
* Updated dependency `transformers:5.17.0` to `5.20.2`

### `dev`

* Updated dependency `exasol-toolbox:10.5.0` to `13.0.0`
* Updated dependency `pytest-exasol-extension:1.0.1` to `1.1.0`
* Updated dependency `pytest-exasol-slc:1.1.1` to `1.2.0`
