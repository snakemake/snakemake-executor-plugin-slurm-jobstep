# Changelog

## [0.6.2](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.6.1...v0.6.2) (2026-12-16)


### Bug Fixes

* Add SLURM_CONF to kept environment variables ([#52](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/52)) ([907b04f](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/907b04fc2fcfb3ca7a9216d4abbe6f60fd017140))
* Add SLURM_MEM_PER_CPU to keep_slurm variables ([#51](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/51)) ([72ab05c](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/72ab05c31ded0fd9c26060fe80677b0f0ba6e1ad))
* Add SLURM_MEM_PER_NODE to keep_slurm variables ([#59](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/59)) ([7a47d57](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/7a47d57e167a576c4890c8c9c5afef3c87aedc4f))
* Circumvent problematic Slurm re-submission ([#49](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/49)) ([a4b6327](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/a4b63272aadf77fd5d91ff5e2fa391dbc24afc60))
* Stabilize Dependabot security updates by ignoring unresolved GitPython advisory target ([#56](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/56)) ([d1c1910](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/d1c1910eab7657b0e67a472f1271d218b627f14f))
* take the maximum with 1 when passing job.threads to slurm ([#60](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/60)) ([cad0f01](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/cad0f0177646bcd115d07c1050d9a13d2f5e4e53))

## [0.6.1](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.6.0...v0.6.1) (2026-05-27)


### Bug Fixes

* safer gpu usage - dropping SLURM env to avoid conflicting vars, … ([#46](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/46)) ([d0c515c](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/d0c515c40179e5b959c239247c6f3819068bd8c5))

## [0.6.0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.5.0...v0.6.0) (2026-03-25)


### Features

* improved array memory handling ([#42](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/42)) ([9dbf4e7](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/9dbf4e750e2e1b47ce2bc49a066770afc0497e7c))
* update and relaxing requirements ([#44](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/44)) ([08d4a60](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/08d4a60d300d28da804af0bfd0ebe442ed7c27af))

## [0.5.0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.4.0...v0.5.0) (2026-03-18)


### Features

* added handing and unpacking of job information for array jobs ([#40](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/40)) ([ff08ea9](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/ff08ea954612c3638129c832c091f9461a3cb92b))

## [0.4.0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.3.0...v0.4.0) (2025-12-15)


### Features

* pass a bash script to srun rather than the command directly ([#37](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/37)) ([46b39e7](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/46b39e7f8f4a7ed49d436fd487ff294f206392ba))

## [0.3.0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.2.1...v0.3.0) (2025-02-15)


### Features

* cpu-function altered to support cpus-per-gpu, too ([#28](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/28)) ([30fecc3](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/30fecc3f96b238ad5a4cfdc82d55b5490b8b1524))


### Bug Fixes

* gres ([#31](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/31)) ([bfa338e](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/bfa338ed2e226db9980d954a0aef6c0518daa6fe))

## [0.2.1](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.2.0...v0.2.1) (2024-04-11)


### Bug Fixes

* cgroup confinement ([#23](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/23)) ([f8a0bfc](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/f8a0bfc3d44ff818a99b3f935c58360f485def97))

## [0.2.0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.11...v0.2.0) (2024-04-06)


### Features

* improved debug messages ([#21](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/21)) ([344ca68](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/344ca68a23e3bb3703a83738163f88df144fac82))

## [0.1.11](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.10...v0.1.11) (2024-03-11)


### Bug Fixes

* avoid redundant steps related to shared fs usage ([#19](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/19)) ([a3379bb](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/a3379bb76933703f77fae13d2a850eef053bc396))

## [0.1.10](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.9...v0.1.10) (2024-01-16)


### Bug Fixes

* fix group job execution ([#14](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/14)) ([a23e8f5](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/a23e8f5bfe53a6d0db93025761faa3d61b112865))

## [0.1.9](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.8...v0.1.9) (2024-01-13)


### Bug Fixes

* fix parallelism in case of group jobs ([#12](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/issues/12)) ([6c06d14](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/6c06d14078d1c9a1e002b1d9643fc9d3a9c056d1))

## [0.1.8](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.7...v0.1.8) (2023-12-08)


### Documentation

* update metadata ([903b2ea](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/903b2eaf89f3091d47f981250fe759aa976de3cb))

## [0.1.7](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.6...v0.1.7) (2023-12-06)


### Documentation

* update author encoding ([bafb5f1](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/bafb5f1153ab66c35261572d17217803207c28f4))

## [0.1.6](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.5...v0.1.6) (2023-11-20)


### Bug Fixes

* adapt to interface changes ([01cb97d](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/01cb97dc253ffb4d803477c73b89a8f2f0ab0e14))

## [0.1.5](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.4...v0.1.5) (2023-10-27)


### Bug Fixes

* fix release ci ([7134199](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/7134199cb61d34268af5bd43a17c41ba4aa6d24e))

## [0.1.4](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.3...v0.1.4) (2023-10-27)


### Bug Fixes

* adapt to changes in main branch of snakemake ([967095a](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/967095a05e1e82759608a9d9570714c6bb46c82b))

## [0.1.3](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.2...v0.1.3) (2023-09-21)


### Bug Fixes

* update dependencies ([ae5e7b0](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/ae5e7b07c46569a8ecabada42ead97b8e991a8c7))

## [0.1.2](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.1...v0.1.2) (2023-09-20)


### Bug Fixes

* adapt to changes in snakemake-interface-executor-plugins ([e8ef5e7](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/e8ef5e74b09806a2b916da86a6bccf9469b17b36))

## [0.1.1](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/compare/v0.1.0...v0.1.1) (2023-09-11)


### Bug Fixes

* adapt to API changes ([00698a8](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/00698a8548db27034da3dd9dee5fd67f32656042))

## 0.1.0 (2023-09-08)


### Bug Fixes

* adapt to API changes ([844f3ee](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/844f3ee68b54d9ec1eb5e6ef7395171851d912d8))
* fix dependency versions ([ab4426f](https://github.com/snakemake/snakemake-executor-plugin-slurm-jobstep/commit/ab4426f3d0fe6a0a82c1985737ea1da093f5dd9e))
