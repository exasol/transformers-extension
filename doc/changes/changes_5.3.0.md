# 5.3.0 - 2026-12-08

## Summary

This release drops support for Python version less than 3.11.5, adds support for Python 3.14, fixes vulnerabilities by updating dependencies incl. PTB from version 10 to 13, incl. updates to the GitHub workflows and simplifying the workflows by engaging the new PTB option `--paths` to execute only selected integration tests.

## Security Issues

This release fixes vulnerabilities by updating dependencies:

| Dependency | Vulnerability | Affected | Fixed in |
|------------|---------------|----------|----------|
| black | CVE-2026-114134 | 26.5.1 | 26.10.1 |
| certifi | PYSEC-2026-4320 | 2026.7.22 | 2026.10.18 |
| filelock | CVE-2026-112907 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112908 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112909 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112910 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112911 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112912 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112913 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112915 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112935 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112936 | 3.32.7 | 4.0.9 |
| filelock | CVE-2026-112938 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112939 | 3.32.7 | 4.2.1 |
| filelock | CVE-2026-112940 | 3.32.7 | 4.2.1 |
| gitpython | CVE-2026-110855 | 3.1.62 | 3.2.0 |
| gitpython | CVE-2026-110856 | 3.1.62 | 3.2.0 |
| gitpython | CVE-2026-110857 | 3.1.62 | 3.2.0 |
| gitpython | CVE-2026-110858 | 3.1.62 | 3.2.0 |
| gitpython | CVE-2026-110859 | 3.1.62 | 3.2.0 |
| gitpython | CVE-2026-114145 | 3.1.62 | 3.2.1 |
| msgpack | CVE-2026-114613 | 1.2.2 | 1.2.3 |
| pylint | CVE-2026-114608 | 4.0.8 | 4.0.9 |
| setuptools | GHSA-xmj3-9gf7-h52w | 84.0.0 | 84.1.0 |
| soupsieve | CVE-2026-126191 | 2.9.2 | 3.0.2 |
| soupsieve | CVE-2026-126192 | 2.9.2 | 2.10.0 |
| soupsieve | CVE-2026-126193 | 2.9.2 | 3.0.2 |
| tornado | CVE-2026-115927 | 6.5.10 | 6.6 |
| tornado | CVE-2026-116577 | 6.5.10 | 6.6 |
| tornado | CVE-2026-116578 | 6.5.10 | 6.6 |
| virtualenv | PYSEC-2026-4372 | 21.9.1 | 21.14.10 |
| virtualenv | PYSEC-2026-4373 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4374 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4375 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4376 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4377 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4378 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4379 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4380 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4381 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4382 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4383 | 21.9.1 | 21.14.9 |
| virtualenv | PYSEC-2026-4384 | 21.9.1 | 21.14.7 |
| virtualenv | PYSEC-2026-4385 | 21.9.1 | 21.14.4 |
| virtualenv | PYSEC-2026-4386 | 21.9.1 | 21.14.2 |
| virtualenv | PYSEC-2026-4387 | 21.9.1 | 21.14.2 |

## Breaking Changes

This release drops support for Python 3.10 and raises the minimum supported Python version to 3.11.5 to avoid vulnerabilities, e.g. in `soupsieve`.

## Refactorings

* #429: Removed support for Python 3.10, added support for Python 3.14, and updated to exasol-toolbox version 13.0.0
* #436: Simplified CI workflows by using new CLI option `--paths` available with PTB version 13
* #439: Made `test_deploy_cli` independent of Exasol connection named `EXA_AI_MODEL_LOCATION`
* #332: Unpinned dependency declaration to `numpy`

## Dependency Updates

### `main`

* Updated dependency `exasol-bucketfs:2.3.0` to `2.3.1`
* Updated dependency `exasol-python-extension-common:0.16.0` to `1.0.0`
* Updated dependency `torch:2.14.0` to `2.14.1`
* Updated dependency `numpy:1.26.4` to `2.4.6`

### `dev`

* Updated dependency `exasol-toolbox:10.5.0` to `13.0.0`
* Updated dependency `pytest-exasol-extension:1.0.1` to `1.1.0`
* Updated dependency `pytest-exasol-slc:1.1.1` to `1.2.0`
